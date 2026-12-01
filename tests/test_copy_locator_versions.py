import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copy_locator import BLOCK_SIZE, HIDDEN_LAYERS, VERSIONS, CopyLocator
from copy_locator import create_locator, generate_copy_locator, get_loss_fn
from copy_locator import summarize_blocks, v3
from copy_locator.common import MIN_COPY, StageTracker, StartIndex
from copy_locator.common import right_window_mean
from copy_locator.v3.session import RIGHT_WINDOW
from infer.sampling import SamplingParams
from infer.spec_decode import DecodeStats, generate_with_copy

DIMS = {"d_model": 32, "d": 16, "d_span": 8}

class TinyCache:
  def reset(self):
    self.seq_len = 0
    self.is_prefill = True

  def snapshot(self):
    return self.seq_len

  def restore(self, snapshot):
    self.seq_len = snapshot

class TinyBackbone(nn.Module):
  def __init__(self, prompt, target):
    super().__init__()
    vocab = 64
    self.embedding = nn.Embedding(vocab, DIMS["d_model"])
    following = torch.tensor((prompt + target + [0])[1:])
    logits = torch.full((len(following), vocab), -torch.inf)
    logits.scatter_(1, following[:, None], 0.)
    # Sample between plausible alternatives during verification and in AR.
    logits[len(prompt), target[1] + 1] = -1.4
    logits[len(following) - 2, target[-1] + 1] = -0.1
    self.register_buffer("logits", logits)

  def forward(
    self, positions, ids, cache, *, return_hidden, hidden_layers,
    logits_to_keep,
  ):
    cache.seq_len += len(ids)
    logits = self.logits[positions]
    if logits_to_keep:
      logits = logits[-logits_to_keep:]
    hidden = self.embedding(ids)
    return logits, (hidden,) * len(hidden_layers)

def hidden_states(length):
  return tuple(torch.randn(length, DIMS["d_model"]) for _ in HIDDEN_LAYERS)

class CopyLocatorVersionsTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)

  def test_lossless_greedy_and_sampling_with_rollback(self):
    pattern = list(range(1, MIN_COPY + 1))
    prompt = pattern + [40, 41]
    target = pattern + [9, 10, 1, 30, 31, 32, 33, 34, 35, 36]
    model = TinyBackbone(prompt, target).eval()
    for temp, top_k, top_p in ((0., 0, 1.), (0.8, 12, 0.95)):
      ref_rng = torch.Generator().manual_seed(1234)
      expected = generate_with_copy(
        model, TinyCache(), prompt, len(target),
        sampling=SamplingParams(temp, top_k, top_p, ref_rng),
      )
      accepted_prefix = next(
        (i for i, (a, b) in enumerate(zip(pattern, expected)) if a != b),
        len(pattern),
      )
      for version in VERSIONS:
        with self.subTest(version=version, temperature=temp):
          locator = create_locator(version, **DIMS).eval()
          # Prefer a copy while leaving the start and end logits tied.
          with torch.no_grad():
            for weight in locator.parameters():
              weight.zero_()

          def no_copy(features):
            return features.new_full((len(features), 1), -4.)

          rng = torch.Generator().manual_seed(1234)
          stats = DecodeStats(accepted_spans=[])
          cache = TinyCache()
          with patch.object(locator.mlp_no_copy, "forward", no_copy):
            tokens = generate_copy_locator(
              model, cache, locator, prompt, len(target),
              sampling=SamplingParams(temp, top_k, top_p, rng),
              stats=stats,
            )
          self.assertEqual(tokens, expected)
          self.assertTrue(torch.equal(ref_rng.get_state(), rng.get_state()))
          self.assertEqual(cache.seq_len, len(prompt) + len(target))
          self.assertIn((0, accepted_prefix), stats.accepted_spans)
          self.assertIn((7, 1), stats.accepted_spans)
          self.assertLess(stats.accepted_tokens, stats.drafted_tokens)

  def test_v0_u_uses_feature_dimension(self):
    locator = create_locator("v0", **DIMS)
    d = DIMS["d"]
    u = locator.mlp_u(torch.randn(3, 2 * d))
    self.assertEqual(u.shape, (3, d))
    self.assertEqual(locator.mlp_end.gate.in_features, 5 * d)

  def test_all_losses_and_gradients(self):
    tokens = [i % 7 for i in range(96)]
    tokens[82] = 99
    prompt_len = 70
    anchors = [(85, 8, 15), (82, -1, -1), (70, 28, 40), (83, -1, -1)]
    hidden = hidden_states(len(tokens) - 1)
    n_output = len(tokens) - 1 - prompt_len
    segments = torch.tensor([0] * prompt_len + [2] * n_output)
    components = {
      "v0": ("start", "end"),
      "v1": ("start_block", "start_tok", "end_block", "end_tok"),
      "v2": ("start", "end_block", "end_tok"),
      "v3_128": ("start", "end_block", "end_tok"),
      "v3_256": ("start", "end_block", "end_tok"),
      "v4": ("start", "end_block", "end_tok"),
    }
    for version in VERSIONS:
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS)
        x = locator(hidden, segments)
        loss_fn = get_loss_fn(version)
        losses = loss_fn(locator, x, tokens, prompt_len, anchors)
        self.assertCountEqual(losses, components[version])
        for loss in losses.values():
          self.assertTrue(loss.isfinite())
          self.assertGreater(loss.item(), 0.)
        sum(losses.values()).backward()
        for p in locator.parameters():
          self.assertIsNotNone(p.grad)
          self.assertTrue(p.grad.isfinite().all())
        for name, p in locator.named_parameters():
          if name.endswith("down.weight") or name.startswith("projs."):
            self.assertGreater(p.grad.abs().sum().item(), 0., name)
        negatives = loss_fn(locator, x, tokens, prompt_len, [(82, -1, -1)])
        for key, value in negatives.items():
          self.assertTrue(value.isfinite())
          if key.startswith("end") or key == "start_tok":
            self.assertEqual(value.item(), 0.)

  def test_anchor_losses_cannot_see_uncommitted_features(self):
    tokens = [i % 7 for i in range(100)]
    visible = 50
    anchors = [(visible, 8, 37)]
    x = torch.randn(len(tokens) - 1, DIMS["d"])
    for version in VERSIONS:
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS)
        loss_fn = get_loss_fn(version)
        prefix_losses = loss_fn(locator, x[:visible], tokens, visible, anchors)
        full_losses = loss_fn(locator, x, tokens, visible, anchors)
        torch.testing.assert_close(prefix_losses, full_losses)

  def test_session_commits_preserve_segments_and_block_summaries(self):
    prompt = list(range(BLOCK_SIZE - 2))
    cot, output = [60, 62, 63], [61, 62, 63]
    tokens = prompt + cot + output
    segments = torch.tensor(
      [0] * len(prompt) + [1] * len(cot) + [2] * len(output),
    )
    hidden = hidden_states(len(tokens))
    for version in VERSIONS:
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS).eval()
        session = locator.new_session(
          prompt, len(cot) + len(output), cot_end_ids=(62, 63),
        )
        for end in (len(prompt), len(prompt) + 2, len(tokens)):
          start = session.visible
          session.commit(tokens[start:end], [h[start:end] for h in hidden])
        expected = locator.encode_step(hidden, segments)
        torch.testing.assert_close(session.x, expected)
        h, summaries = session.end_features()
        if version in ("v1", "v2", "v3_128", "v3_256", "v4"):
          self.assertIsNone(locator.end_head.mlp_span)
          self.assertIs(session.end_cache.features, session.x)
          self.assertIs(locator.end_head.span_features(expected), expected)
        if h is not None:
          torch.testing.assert_close(
            h, locator.end_head.span_features(expected),
          )
          torch.testing.assert_close(summaries, summarize_blocks(h))

  def test_v3_alias_and_explicit_right_window(self):
    self.assertEqual(create_locator("v3", **DIMS).right_window, 256)
    for version in ("v3_128", "v3_256", "v3"):
      with self.subTest(version=version):
        locator = create_locator(version, right_window=64, **DIMS)
        self.assertIs(type(locator), v3.CopyLocator)
        self.assertEqual(locator.right_window, 64)
        self.assertIs(get_loss_fn(version), v3.loss_fn)

  @torch.no_grad()
  def test_v3_incremental_preprojection_matches_uncached(self):
    for version, window in (("v3_128", 128), ("v3_256", 256), ("v4", 256)):
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS).eval()
        self.assertEqual(locator.right_window, window)
        locator.mlp_start.norm.weight.uniform_(-0.3, 0.3)
        prompt_len = window - 6
        tokens = [i % 3 for i in range(window + 81)]
        hidden = hidden_states(len(tokens))
        session = locator.new_session(
          tokens[:prompt_len], len(tokens) - prompt_len,
        )
        for end in (prompt_len, window - 1, window, window + 24, len(tokens)):
          with self.subTest(visible=end):
            start = session.visible
            session.commit(tokens[start:end], [h[start:end] for h in hidden])
            x = session.x[:end]
            candidates = session.candidates(0)
            positions, overlaps = torch.tensor(candidates).T
            self.assertGreater(len(candidates), 32)
            ready = max(0, end - window + 1)
            self.assertEqual(session.preproj.ready, ready)
            with patch.object(
              session.preproj, "project", wraps=session.preproj.project,
            ) as project:
              cached = session.start_kwargs(candidates)
            project.assert_called_once()
            self.assertEqual(
              project.call_args.args[0].tolist(),
              [pos for pos, _ in candidates if pos >= ready],
            )
            features = locator.candidate_features(
              x, session.prefix, positions, torch.tensor(end),
            )
            expected = [x[positions]]
            windows = (window,)
            if version == "v4":
              prev = x[(positions - 1).clamp_min(0)]
              expected.append(prev.masked_fill((positions == 0)[:, None], 0))
              windows = (8, window)
            for w in windows:
              expected.append(torch.stack([
                x[pos : min(pos + w, end)].mean(0)
                for pos, _ in candidates
              ]))
            torch.testing.assert_close(features, torch.cat(expected, dim=1))
            args = (x, torch.tensor([end]), positions[None], overlaps[None])
            fresh = locator.start_logits(*args)
            result = locator.start_logits(*args, **cached)
            # Preprojection changes the order of floating-point operations.
            torch.testing.assert_close(fresh, result, rtol=1e-5, atol=1e-6)

  def test_v4_trigger_uses_total_copy_probability(self):
    locator = create_locator("v4", **DIMS).eval()
    prompt = [7, 9, 8, 7, 1, 2, 3, 4, 5, 6]
    session = locator.new_session(prompt, 10)
    strict = locator.new_session(prompt, 10, min_start_prob=0.65)
    hidden = hidden_states(len(prompt))
    for s in (session, strict):
      s.commit(prompt, hidden)
    # Neither start beats NO_COPY alone, but their combined mass is 0.6.
    logits = torch.tensor([[0.4, 0.25, 0.35]]).log()
    with (
      patch.object(locator, "start_logits", return_value=logits),
      patch.object(locator, "predict_end", return_value=torch.tensor([8])),
    ):
      self.assertEqual(session.candidates(7), [(0, 0), (3, 0)])
      self.assertEqual(session.propose(prompt, None, 7, 10), prompt[3:8])
      self.assertEqual(strict.propose(prompt, None, 7, 10), [])
      session.commit([8], hidden_states(1))
      self.assertEqual(session.candidates(7), [(0, 0), (3, 1)])
      history = prompt + [8]
      self.assertEqual(
        session.propose(history, None, 7, MIN_COPY), prompt[3:8],
      )
      self.assertEqual(session.propose(history, None, 7, MIN_COPY - 1), [])

  def test_v4_default_start_threshold_includes_equal_copy_probability(self):
    locator = create_locator("v4", **DIMS)
    overlaps = torch.tensor([0, 1])
    at_threshold = torch.tensor([2., 1., 1.]).log()
    below = torch.tensor([0.51, 0.24, 0.25]).log()
    self.assertEqual(locator.choose_start(at_threshold, overlaps), 1)
    self.assertEqual(locator.choose_start(below, overlaps), 0)

  def test_v4_no_copy_distinguishes_single_candidate_from_tie(self):
    locator = create_locator("v4", **DIMS)
    x = torch.randn(MIN_COPY + 1, DIMS["d"])
    positions = torch.tensor([[-1, -1], [0, -1], [0, 1], [0, 1]])
    visible = torch.full((len(positions),), len(x))
    overlaps = torch.zeros_like(positions)
    scores = torch.tensor([[3., 8.], [3., 8.], [3., 3.], [3., 1.]])
    with (
      patch.object(
        locator.mlp_start, "forward", return_value=scores.unsqueeze(-1),
      ),
      patch.object(
        locator.mlp_no_copy, "forward", wraps=locator.mlp_no_copy.forward,
      ) as no_copy,
    ):
      logits = locator.start_logits(x, visible, positions, overlaps)
    self.assertTrue(logits[:, 0].isfinite().all())
    stats = torch.tensor([
      [0., 0., 0., 0., 0.],
      [3., 3., 0., 0., 0.],
      [3., 3., 0., 0., 1.],
      [3., 2., 1., 2., 1.],
    ])
    expected = torch.cat((x[visible - 1], stats), dim=1)
    torch.testing.assert_close(no_copy.call_args.args[0], expected)

  def test_legacy_greedy_and_joint_end_search(self):
    locator = create_locator("v2", **DIMS)
    head = locator.end_head
    x = torch.zeros(5 * BLOCK_SIZE, DIMS["d"])
    visible, left = torch.tensor([len(x)]), torch.tensor([0])
    args = (x, x, visible, left, summarize_blocks(x))
    block_scores = torch.tensor([[4., 3.5, 3., 2.5, 2.49]])
    scores = torch.zeros((5, BLOCK_SIZE))
    scores[0, :MIN_COPY - 1] = -torch.inf
    scores[3:].fill_(-torch.inf)
    scores[3, 0], scores[3, 7], scores[4, 1] = 0., 2., 0.

    def end_tokens(h, visible, left, blocks, prefix):
      return scores[blocks]

    with (
      patch.object(head, "end_blocks", return_value=(block_scores, ())),
      patch.object(head, "end_tokens", side_effect=end_tokens),
    ):
      greedy = locator.predict_end(x, visible, left)
      joint = head.predict(*args, top_blocks=4)
      all_blocks = head.predict(*args, top_blocks=5)
    self.assertEqual(greedy.item(), MIN_COPY)
    self.assertEqual(joint.item(), 3 * BLOCK_SIZE + 8)
    self.assertEqual(all_blocks.item(), 4 * BLOCK_SIZE + 2)

  def test_v3_end_throughput_balances_tail_confidence_and_cost(self):
    x = torch.zeros(BLOCK_SIZE, DIMS["d"])
    visible, left = torch.tensor([24, 29]), torch.tensor([3, 6])
    short_ends, long_ends = left + MIN_COPY, left + 20
    rows = torch.arange(len(left))
    scores = torch.full((len(left), BLOCK_SIZE), -torch.inf)
    scores[rows, short_ends - 1] = torch.tensor([0.8, 0.05]).log()
    scores[rows, long_ends - 1] = torch.tensor([0.2, 0.95]).log()
    blocks = torch.zeros((len(left), 1))
    for version in ("v3_128", "v3_256"):
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS)
        head = locator.end_head
        self.assertEqual(locator.end_cost_ratio, 0.005)
        with (
          patch.object(head, "end_blocks", return_value=(blocks, ())),
          patch.object(head, "end_tokens", return_value=scores),
        ):
          low_cost = locator.predict_end(x, visible, left)
          locator.end_cost_ratio = 0.05
          high_cost = locator.predict_end(x, visible, left)
        # At high cost the uncertain 20-token draft yields 9 / 2 < 6 / 1.25.
        torch.testing.assert_close(low_cost, long_ends)
        torch.testing.assert_close(
          high_cost, torch.stack((short_ends[0], long_ends[1])),
        )

  def test_v4_top_four_end_throughput_search(self):
    locator = create_locator("v4", **DIMS)
    head = locator.end_head
    x = torch.zeros(4 * BLOCK_SIZE + 13, DIMS["d"])
    visible, left = torch.tensor([len(x)]), torch.tensor([3])
    block_scores = torch.tensor([[0.26, 0.21, 0.19, 0.18, 0.16]]).log()
    scores = torch.full((5, BLOCK_SIZE), -torch.inf)
    scores[torch.arange(5), [8, 10, 15, 20, 8]] = 0.

    def end_tokens(h, visible, left, blocks, prefix):
      return scores[blocks]

    with (
      patch.object(head, "end_blocks", return_value=(block_scores, ())),
      patch.object(head, "end_tokens", side_effect=end_tokens) as tokens,
    ):
      best = locator.predict_end(x, visible, left)
    self.assertEqual(locator.end_cost_ratio, 0.005)
    self.assertEqual(tokens.call_args.args[3].tolist(), [0, 1, 2, 3])
    # In block 3 survival drops from 0.34 to 0.16 after offset 20.
    self.assertEqual(best.item(), 3 * BLOCK_SIZE + 21)
    # The actual head sees five allocated blocks, but only one legal endpoint.
    short_end = locator.predict_end(x, left + MIN_COPY, left)
    torch.testing.assert_close(short_end, left + MIN_COPY)

  def test_v4_start_marginalizes_all_full_matches(self):
    locator = create_locator("v4", **DIMS)
    pattern = list(range(1, MIN_COPY + 1))
    prompt = pattern * 2 + [1, 8, 9, 10, 11]
    tokens = prompt + pattern
    x = torch.randn(len(tokens) - 1, DIMS["d"])
    logits = torch.tensor([[0., 1., 2., 3.]])
    with patch.object(locator, "start_logits", return_value=logits):
      losses = get_loss_fn("v4")(
        locator, x, tokens, len(prompt), [(len(prompt), 0, MIN_COPY)],
      )
    expected = logits.logsumexp(1) - logits[:, 1:3].logsumexp(1)
    torch.testing.assert_close(losses["start"], expected.squeeze(0))

  def test_v4_start_loss_skips_positive_rows_without_full_matches(self):
    locator = create_locator("v4", **DIMS)
    loss_fn = get_loss_fn("v4")
    pattern = list(range(1, MIN_COPY + 1))
    prompt = pattern * 2
    tokens = prompt + pattern + [1] * MIN_COPY
    t = len(prompt)
    matched = (t, 0, MIN_COPY)
    unmatched = (t + MIN_COPY, 0, MIN_COPY)
    x = torch.randn(len(tokens) - 1, DIMS["d"], requires_grad=True)
    expected = loss_fn(locator, x, tokens, t, [matched])["start"].detach()
    for anchors in ([matched, unmatched], [unmatched]):
      with self.subTest(anchors=anchors):
        losses = loss_fn(locator, x, tokens, t, anchors)
        self.assertTrue(all(loss.isfinite() for loss in losses.values()))
        start = losses["start"]
        target = expected if matched in anchors else x.new_zeros(())
        torch.testing.assert_close(start, target)
        (grad,) = torch.autograd.grad(start, x)
        self.assertTrue(grad.isfinite().all())
        if matched not in anchors:
          self.assertGreater(losses["end_tok"].item(), 0.)
          torch.testing.assert_close(grad, torch.zeros_like(grad))

  def test_v2_session_recalls_all_legal_same_token_starts(self):
    locator = create_locator("v2", **DIMS).eval()
    prompt = [1] * 48
    session = locator.new_session(prompt, MIN_COPY)
    session.commit(prompt, hidden_states(len(prompt)))
    self.assertGreater(len(session.candidates(1)), 32)
    self.assertEqual(
      session.candidates(1),
      [(pos, pos) for pos in range(len(prompt) - MIN_COPY + 1)],
    )

  def test_v2_loss_targets_labeled_start_outside_top_32(self):
    locator = create_locator("v2", **DIMS)
    pattern = list(range(1, MIN_COPY + 1))
    # Both copies match, but Top-32 would drop both on zero left overlap.
    prompt = pattern * 2 + [1] * 48 + [MIN_COPY + 1]
    t = len(prompt)
    x = torch.randn(t, DIMS["d"])
    session = locator.new_session(prompt, MIN_COPY)
    positions, overlaps = torch.tensor(session.candidates(1)).T
    logits = locator.start_logits(
      x, torch.tensor([t]), positions[None], overlaps[None],
    )
    losses = get_loss_fn("v2")(
      locator, x, prompt + pattern, t, [(t, MIN_COPY, 2 * MIN_COPY)],
    )
    torch.testing.assert_close(losses["start"], -logits.log_softmax(1)[0, 2])

  def test_v2_default_and_start_threshold(self):
    locator = create_locator(**DIMS)
    self.assertIsInstance(locator, CopyLocator)
    self.assertIs(get_loss_fn(), get_loss_fn("v2"))
    logits = torch.tensor([0.45, 0.55]).log()
    overlaps = torch.tensor([0])
    self.assertEqual(locator.choose_start(logits, overlaps), 1)
    pick = locator.choose_start(logits, overlaps, min_start_prob=0.6)
    self.assertEqual(pick, 0)

  def test_shared_feature_helpers(self):
    # Negative tail values must not be replaced by zeros when max pooling.
    x = -torch.arange(1., BLOCK_SIZE + 3)[:, None]
    sums, maxes = summarize_blocks(x)
    self.assertEqual(sums[-1].item(), x[-2:].sum().item())
    self.assertEqual(maxes[-1].item(), x[-2].item())
    for window in (8, RIGHT_WINDOW):
      expected = torch.stack([x[i : i + window].mean(0) for i in range(len(x))])
      torch.testing.assert_close(right_window_mean(x, window), expected)
    stage = StageTracker((7, 8))
    self.assertEqual(stage.segments([7, 8], prompt=True), [0, 0])
    self.assertEqual(stage.segments([9, 7]), [1, 1])
    self.assertEqual(stage.segments([8, 9, 7]), [1, 2, 2])
    ids = [1] * 48
    index = StartIndex(ids)
    for extra in ([], [2, 1], [1, 1]):
      ids += extra
      index.extend(extra)
      expected = []
      for pos in range(len(ids) - MIN_COPY + 1):
        if ids[pos] == 1:
          overlap = 0
          while pos > overlap and ids[pos - overlap - 1] == ids[-overlap - 1]:
            overlap += 1
          expected.append((pos, overlap))
      self.assertEqual(index.candidates(1), expected)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
