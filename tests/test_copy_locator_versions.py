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
from copy_locator import summarize_blocks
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
          # Prefer a copy, then break ties by the first start and earliest end.
          with torch.no_grad():
            for weight in locator.parameters():
              weight.zero_()

          def no_copy(features):
            return features.new_full((len(features), 1), -4.)

          rng = torch.Generator().manual_seed(1234)
          stats = DecodeStats(accepted_spans=[])
          cache = TinyCache()
          kwargs = {"min_start_prob": 0.} if version == "v3" else {}
          with patch.object(locator.mlp_no_copy, "forward", no_copy):
            tokens = generate_copy_locator(
              model, cache, locator, prompt, len(target),
              sampling=SamplingParams(temp, top_k, top_p, rng),
              stats=stats, **kwargs,
            )
          self.assertEqual(tokens, expected)
          self.assertTrue(torch.equal(ref_rng.get_state(), rng.get_state()))
          self.assertEqual(cache.seq_len, len(prompt) + len(target))
          self.assertIn((0, accepted_prefix), stats.accepted_spans)
          self.assertIn((7, 1), stats.accepted_spans)
          self.assertLess(stats.accepted_tokens, stats.drafted_tokens)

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
      "v3": ("start", "end_block", "end_tok", "end_overrun"),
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
        if version in ("v1", "v2"):
          self.assertIsNone(locator.end_head.mlp_span)
          self.assertIs(session.end_cache.features, session.x)
          self.assertIs(locator.end_head.span_features(expected), expected)
        elif version in ("v3", "v4"):
          self.assertIsNotNone(locator.end_head.mlp_span)
          self.assertIsNot(session.end_cache.features, session.x)
          self.assertEqual(h.shape[-1], DIMS["d_span"])
        if h is not None:
          torch.testing.assert_close(
            h, locator.end_head.span_features(expected),
          )
          torch.testing.assert_close(summaries, summarize_blocks(h))

  def test_v3_incremental_preprojection_matches_uncached(self):
    locator = create_locator("v3", **DIMS).eval()
    with torch.no_grad():
      locator.mlp_start.norm.weight.uniform_(-0.3, 0.3)
    prompt_len = RIGHT_WINDOW - 6
    tokens = [i % 3 for i in range(RIGHT_WINDOW + 81)]
    hidden = hidden_states(len(tokens))
    session = locator.new_session(tokens[:prompt_len], len(tokens) - prompt_len)
    for end in (prompt_len, RIGHT_WINDOW - 1, RIGHT_WINDOW, 280, len(tokens)):
      with self.subTest(visible=end):
        start = session.visible
        session.commit(tokens[start:end], [h[start:end] for h in hidden])
        x = session.x[:end]
        candidates = session.candidates(0)
        positions, overlaps = torch.tensor(candidates).T
        self.assertGreater(len(candidates), 32)
        ready = max(0, end - RIGHT_WINDOW + 1)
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
        args = (x, torch.tensor([end]), positions[None], overlaps[None])
        fresh = locator.start_logits(*args)
        result = locator.start_logits(*args, **cached)
        self.assertTrue(torch.allclose(fresh, result, atol=1e-5))

  def test_v4_hot_and_cold_trigger_use_total_copy_probability(self):
    locator = create_locator("v4", **DIMS).eval()
    prompt = [7, 9, 8, 7, 1, 2, 3, 4, 5, 6]
    session = locator.new_session(prompt, 10)
    session.commit(prompt, hidden_states(len(prompt)))
    # Neither start beats NO_COPY alone, but their combined mass is 0.6.
    logits = torch.tensor([[0.4, 0.25, 0.35]]).log()
    with (
      patch.object(locator, "start_logits", return_value=logits),
      patch.object(locator, "predict_end", return_value=torch.tensor([8])),
    ):
      self.assertEqual(session.candidates(7), [(0, 0), (3, 0)])
      self.assertEqual(session.propose(prompt, None, 7, 10), [])
      session.commit([8], hidden_states(1))
      self.assertEqual(session.candidates(7), [(0, 0), (3, 1)])
      self.assertEqual(
        session.propose(prompt + [8], None, 7, MIN_COPY), prompt[3:8],
      )
      self.assertEqual(session.propose(prompt + [8], None, 7, MIN_COPY - 1), [])

  def test_v4_top_four_joint_end_search(self):
    locator = create_locator("v4", **DIMS)
    head = locator.end_head
    x = torch.zeros(5 * BLOCK_SIZE, DIMS["d"])
    h = torch.zeros(len(x), DIMS["d_span"])
    visible, left = torch.tensor([len(x)]), torch.tensor([0])
    summaries = summarize_blocks(h)
    block_scores = torch.tensor([[4., 3.5, 3., 2.5, 2.49]])
    scores = torch.zeros((5, BLOCK_SIZE))
    scores[3:].fill_(-torch.inf)
    scores[3, 0], scores[3, 7], scores[4, 1] = 0., 2., 0.

    def end_tokens(h, visible, left, blocks, prefix):
      return scores[blocks]

    with (
      patch.object(head, "end_blocks", return_value=(block_scores, ())),
      patch.object(head, "end_tokens", side_effect=end_tokens) as tokens,
    ):
      greedy = head.predict(x, h, visible, left, summaries)
      joint = locator.predict_end(x, visible, left, h, summaries)
      self.assertEqual(tokens.call_args.args[3].tolist(), [0, 1, 2, 3])
      all_blocks = head.predict(x, h, visible, left, summaries, top_blocks=5)
    self.assertEqual(greedy.item(), 1)
    self.assertEqual(joint.item(), 3 * BLOCK_SIZE + 8)
    self.assertEqual(all_blocks.item(), 4 * BLOCK_SIZE + 2)
    # The actual head sees five allocated blocks, but only one legal block.
    short_end = locator.predict_end(x, torch.tensor([MIN_COPY]), left)
    self.assertEqual(short_end.item(), MIN_COPY)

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

  def test_v2_session_recalls_all_legal_same_token_starts(self):
    locator = create_locator("v2", **DIMS).eval()
    prompt = [1] * 48
    session = locator.new_session(prompt, MIN_COPY)
    session.commit(prompt, hidden_states(len(prompt)))
    self.assertIsNone(session.max_cands)
    self.assertGreater(len(session.candidates(1)), 32)
    self.assertEqual(
      session.candidates(1),
      [(pos, pos) for pos in range(len(prompt) - MIN_COPY + 1)],
    )

  def test_v2_loss_keeps_older_full_match(self):
    locator = create_locator("v2", **DIMS)
    pattern = list(range(1, MIN_COPY + 1))
    # The last token makes all left overlaps zero, so Top-32 drops position 0.
    prompt = pattern + [1] * 48 + [MIN_COPY + 1]
    t = len(prompt)
    x = torch.randn(t, DIMS["d"])
    session = locator.new_session(prompt, MIN_COPY)
    positions, overlaps = torch.tensor(session.candidates(1)).T
    logits = locator.start_logits(
      x, torch.tensor([t]), positions[None], overlaps[None],
    )
    losses = get_loss_fn("v2")(
      locator, x, prompt + pattern, t, [(t, 0, MIN_COPY)],
    )
    torch.testing.assert_close(losses["start"], -logits.log_softmax(1)[0, 1])

  def test_v2_default_and_legacy_state_dict(self):
    locator = create_locator(**DIMS)
    self.assertIsInstance(locator, CopyLocator)
    self.assertIs(get_loss_fn(), get_loss_fn("v2"))
    legacy = {
      k.removeprefix("end_head."): v for k, v in locator.state_dict().items()
    }
    restored = CopyLocator(**DIMS)
    restored.load_state_dict(legacy)
    torch.testing.assert_close(restored.state_dict(), locator.state_dict())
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
    full, capped = StartIndex(ids, max_cands=None), StartIndex(ids)
    for extra in ([], [2, 1], [1, 1]):
      ids += extra
      full.extend(extra)
      capped.extend(extra)
      expected = []
      for pos in range(len(ids) - MIN_COPY + 1):
        if ids[pos] == 1:
          overlap = 0
          while pos > overlap and ids[pos - overlap - 1] == ids[-overlap - 1]:
            overlap += 1
          expected.append((pos, overlap))
      self.assertEqual(full.candidates(1), expected)
      ranked = sorted(expected, key=lambda pair: pair[::-1], reverse=True)
      self.assertEqual(capped.candidates(1), ranked[:32])

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
