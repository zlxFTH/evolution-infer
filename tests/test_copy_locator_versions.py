import sys
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copy_locator import BLOCK_SIZE, HIDDEN_LAYERS, VERSIONS, CopyLocator
from copy_locator import create_locator, generate_copy_locator, get_loss_fn
from copy_locator import summarize_blocks, train, v3
from copy_locator.common import MIN_COPY, FeatureEncoder, StageTracker
from copy_locator.common import StartIndex, right_window_mean
from copy_locator.v3.session import RIGHT_WINDOW, Session
from copy_locator.v5.session import Session as V5Session
from copy_locator.v6.session import Session as V6Session
from infer.decode.sampling import SamplingParams
from infer.decode.spec_decode import DecodeStats, generate_with_copy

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
          with ExitStack() as stack:
            stack.enter_context(
              patch.object(locator.mlp_no_copy, "forward", no_copy),
            )
            if hasattr(locator, "fine_no_copy"):
              stack.enter_context(
                patch.object(locator.fine_no_copy, "forward", no_copy),
              )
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
      "v5": ("start", "end_block", "end_tok"),
      "v6": ("coarse", "start", "end_block", "end_tok"),
      "v7": ("coarse", "start", "end_block", "end_tok"),
    }
    for version in VERSIONS:
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS)
        x = locator(hidden, segments)
        loss_fn = get_loss_fn(version)
        kwargs, negative_kwargs = {}, {}
        if version in ("v5", "v6", "v7"):
          idx = [t - 1 for t, _, _ in anchors]
          q = locator.encode_query([h[idx] for h in hidden], segments[idx])
          kwargs, negative_kwargs = {"q": q}, {"q": q[1:2]}
        losses = loss_fn(locator, x, tokens, prompt_len, anchors, **kwargs)
        self.assertCountEqual(losses, components[version])
        for loss in losses.values():
          self.assertTrue(loss.isfinite())
          self.assertGreater(loss.item(), 0.)
        if version in ("v5", "v6", "v7"):
          (grad,) = torch.autograd.grad(losses["start"], q, retain_graph=True)
          self.assertGreater(grad.abs().sum().item(), 0.)
          end_loss = losses["end_block"] + losses["end_tok"]
          (grad,) = torch.autograd.grad(end_loss, q, retain_graph=True)
          self.assertGreater(grad[[0, 2]].abs().sum().item(), 0.)
          torch.testing.assert_close(grad[[1, 3]], torch.zeros_like(grad[:2]))
        sum(losses.values()).backward()
        for p in locator.parameters():
          self.assertIsNotNone(p.grad)
          self.assertTrue(p.grad.isfinite().all())
        for name, p in locator.named_parameters():
          if name.endswith("down.weight") or name.startswith(
            ("projs.", "query_encoder.projs."),
          ):
            self.assertGreater(p.grad.abs().sum().item(), 0., name)
        negatives = loss_fn(
          locator, x, tokens, prompt_len, [(82, -1, -1)], **negative_kwargs,
        )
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
          if version in ("v5", "v6", "v7"):
            q = locator.encode_query(
              [h[end - 1 : end] for h in hidden], segments[end - 1 : end],
            )
            torch.testing.assert_close(session.last_q, q)
        expected = locator.encode_step(hidden, segments)
        torch.testing.assert_close(session.x, expected)
        h, summaries = session.end_features()
        if version != "v0":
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
  def test_incremental_preprojection_matches_uncached(self):
    versions = (("v3_128", 128), ("v3_256", 256), ("v4", 256), ("v5", 256))
    for version, window in versions:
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
        self.assertIs(type(session), V5Session if version == "v5" else Session)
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
            right = torch.stack([
              x[pos : min(pos + window, end)].mean(0) for pos, _ in candidates
            ])
            expected = torch.cat((x[positions], right), dim=1)
            torch.testing.assert_close(features, expected)
            args = (x, torch.tensor([end]), positions[None], overlaps[None])
            kwargs = {"q": session.last_q} if version == "v5" else {}
            fresh = locator.start_logits(*args, **kwargs)
            result = locator.start_logits(*args, **cached, **kwargs)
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
    self.assertEqual(locator.choose_start(below[:1], overlaps[:0]), 0)

  def test_v4_reuses_v3_256_architecture(self):
    locator = create_locator("v4", d_model=DIMS["d_model"])
    self.assertIsInstance(locator, v3.CopyLocator)
    self.assertEqual(locator.right_window, 256)
    d = 512
    self.assertEqual(locator.mlp_start.cand_dim, 2 * d)
    self.assertEqual(locator.mlp_no_copy.gate.in_features, d + 2)
    self.assertIsNone(locator.end_head.mlp_span)
    self.assertEqual(locator.end_head.h_eos.shape, (d,))

  def test_v5_only_adds_an_independent_query_encoder(self):
    baseline = create_locator("v4", **DIMS)
    torch.manual_seed(7)
    locator = create_locator("v5", **DIMS)
    self.assertIsInstance(locator, type(baseline))
    self.assertIsInstance(locator.query_encoder, FeatureEncoder)
    query = dict(locator.query_encoder.named_parameters())
    key = dict(locator.named_parameters())
    self.assertEqual(set(key) - set(dict(baseline.named_parameters())), {
      f"query_encoder.{name}" for name in query
    })
    for name, param in query.items():
      self.assertNotEqual(param.data_ptr(), key[name].data_ptr(), name)
    for name, param in baseline.named_parameters():
      torch.testing.assert_close(key[name], param, rtol=0., atol=0.)

  def test_v5_commit_encodes_only_the_last_query_and_preserves_keys(self):
    locator = create_locator("v5", **DIMS).eval()
    prompt = list(range(1, MIN_COPY + 1))
    session = locator.new_session(prompt, 2)
    self.assertIsNone(session.last_q)
    session.commit(prompt, hidden_states(len(prompt)))
    prev_q = session.last_q
    hidden = hidden_states(2)
    ids, segments = [8, 9], [1, 2]
    encode = locator.encode_query
    with patch.object(locator, "encode_query", wraps=encode) as query:
      session.commit(ids, hidden, segments=segments)
      session.commit([], ())
    query.assert_called_once()
    q_hidden, seg_ids = query.call_args.args
    torch.testing.assert_close(q_hidden, [h[-1:] for h in hidden])
    torch.testing.assert_close(seg_ids, torch.tensor(segments[-1:]))
    torch.testing.assert_close(session.last_q, encode(q_hidden, seg_ids))
    expected = locator.encode_step(hidden, torch.tensor(segments))
    torch.testing.assert_close(session.x[-2:], expected)
    self.assertFalse(torch.allclose(session.last_q, prev_q))
    self.assertFalse(torch.allclose(session.last_q, session.x[-1:]))

  def test_v5_session_passes_query_to_start_and_end(self):
    locator = create_locator("v5", **DIMS).eval()
    prompt = list(range(MIN_COPY))
    session = locator.new_session(prompt, 0)
    session.commit(prompt, hidden_states(len(prompt)))
    head = locator.end_head
    logits = torch.tensor([[0., 1.]])
    with (
      patch.object(locator, "start_logits", return_value=logits) as start,
      patch.object(head, "end_blocks", wraps=head.end_blocks) as end,
    ):
      self.assertEqual(session.locate(0), (0, MIN_COPY))
    self.assertIs(start.call_args.kwargs["q"], session.last_q)
    self.assertIs(end.call_args.kwargs["q"], session.last_q)

  def test_v5_query_gradients_match_across_microbatches(self):
    locator = create_locator("v5", **DIMS)
    split = deepcopy(locator)
    tokens = [i % 7 for i in range(96)]
    prompt_len = 70
    anchors = [(85, 8, 15), (82, -1, -1), (70, 28, 40)]
    hidden = hidden_states(len(tokens) - 1)
    n_output = len(tokens) - 1 - prompt_len
    segments = torch.tensor([0] * prompt_len + [2] * n_output)
    idx = [t - 1 for t, _, _ in anchors]

    def run(model, batch_size):
      q = model.encode_query([h[idx] for h in hidden], segments[idx])
      return train.backward_row(
        model, model(hidden, segments), tokens, prompt_len, anchors,
        get_loss_fn("v5"), len(anchors), 2, batch_size, q=q,
      )

    torch.testing.assert_close(dict(run(locator, 3)), dict(run(split, 1)))
    for a, b in zip(locator.parameters(), split.parameters()):
      torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)

  def test_v5_validation_aligns_queries_with_unsorted_anchors(self):
    locator = create_locator("v5", **DIMS)
    pattern = list(range(1, MIN_COPY + 1))
    prompt, output = pattern * 2, pattern + [98, 99]
    row = dict(prompt_ids=prompt, cot_ids=[], output_ids=output)
    p = len(prompt)
    tokens, segments = prompt + output, [0] * p + [2] * (len(output) - 1)
    anchors = [(p + 5, -1, -1), (p, 0, 5), (p + 6, -1, -1), (p, 5, 10)]
    hidden = hidden_states(len(segments))
    idx = [t - 1 for t, _, _ in anchors]
    q = locator.encode_query(
      [h[idx] for h in hidden], torch.tensor(segments)[idx],
    )
    loss_fn = Mock(wraps=get_loss_fn("v5"))
    proposed = []

    def propose(session, history, hidden, next_id, budget):
      proposed.append(session.last_q)
      return []

    with (
      TemporaryDirectory() as tmp,
      patch.object(train, "sample_anchors", return_value=(
        tokens, segments, anchors,
      )),
      patch.object(train, "microbatch_size", return_value=2),
      patch.object(V5Session, "propose", propose),
      patch.object(locator, "predict_end", wraps=locator.predict_end) as end,
    ):
      path = Path(tmp) / "hidden.pt"
      torch.save(hidden, path)
      counts = train.evaluation_counts(locator, [(row, path)], loss_fn)
    self.assertEqual(counts["data"]["anchors"], len(anchors))
    torch.testing.assert_close(torch.cat(proposed), q[[1, 3, 0, 2]])
    torch.testing.assert_close(
      [call.kwargs["q"] for call in end.call_args_list], [q[1:2], q[3:4]],
    )
    torch.testing.assert_close(
      [call.kwargs["q"] for call in loss_fn.call_args_list], [q[:2], q[2:]],
    )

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
        self.assertEqual(locator.end_cost_ratio, 0.0023)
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

  def test_v3_and_v4_end_throughput_search_only_top_block(self):
    x = torch.zeros(2 * BLOCK_SIZE, DIMS["d"])
    visible, left = torch.tensor([len(x)]), torch.tensor([3])
    short_end, long_end = left + MIN_COPY, left + 20
    block_scores = torch.tensor([[0.98, 0.02]]).log()
    scores = torch.full((2, BLOCK_SIZE), -torch.inf)
    scores[0, [short_end.item() - 1, long_end.item() - 1]] = (
      torch.tensor([0.8, 0.2]).log()
    )
    scores[1, -1] = 0.

    def end_tokens(h, visible, left, blocks, prefix):
      return scores[blocks]

    for version in ("v3_128", "v3_256", "v4"):
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS)
        head = locator.end_head
        self.assertEqual(locator.top_end_blocks, 1)
        self.assertEqual(locator.end_cost_ratio, 0.0023)
        with (
          patch.object(head, "end_blocks", return_value=(block_scores, ())),
          patch.object(head, "end_tokens", side_effect=end_tokens) as tokens,
        ):
          best = locator.predict_end(x, visible, left)
        tokens.assert_called_once()
        self.assertEqual(tokens.call_args.args[3].tolist(), [0])
        # Throughput favors the longer end despite its lower probability.
        torch.testing.assert_close(best, long_end)
        # With two allocated blocks, the real head has just one legal end.
        torch.testing.assert_close(
          locator.predict_end(x, short_end, left), short_end,
        )

  def test_v4_start_marginalizes_all_full_matches(self):
    locator = create_locator("v4", **DIMS)
    pattern = list(range(1, MIN_COPY + 1))
    prompt = pattern * 2 + [1, 8, 9, 10, 11] + [12] * BLOCK_SIZE
    tokens = prompt + pattern
    x = torch.randn(len(tokens) - 1, DIMS["d"])
    anchors = [(len(prompt), 0, MIN_COPY)]
    args = (locator, x, tokens, len(prompt), anchors)
    logits = torch.tensor([[0., 1., 2., 3.]])
    with patch.object(locator, "start_logits", return_value=logits):
      losses = get_loss_fn("v4")(*args)
    expected = logits.logsumexp(1) - logits[:, 1:3].logsumexp(1)
    torch.testing.assert_close(losses["start"], expected.squeeze(0))
    v3_losses = get_loss_fn("v3_256")(*args)
    for key in ("end_block", "end_tok"):
      torch.testing.assert_close(losses[key], v3_losses[key])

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


  @torch.no_grad()
  def test_v6_session_matches_uncached_above_top_m_and_early_exit(self):
    torch.manual_seed(11)
    locator = create_locator(
      "v6", d_model=32, d=16, right_window=12, top_m=4, d_attn=16,
      n_heads=2, early_exit_prob=1.0,
    ).eval()
    locator.mlp_start.norm.weight.uniform_(-0.3, 0.3)
    prompt = [1] * 24 + [2, 3, 4]
    extra = [5, 1, 6, 1]
    tokens = prompt + extra
    hidden = hidden_states(len(tokens))
    session = locator.new_session(prompt, len(extra) + 2)
    self.assertIs(type(session), V6Session)
    session.commit(prompt, [h[:len(prompt)] for h in hidden])
    session.commit(extra, [h[len(prompt):] for h in hidden])
    cands = session.candidates(1)
    self.assertGreater(len(cands), 4)
    pos, ov = torch.tensor(cands).T
    args = (session.x[:len(tokens)], torch.tensor([len(tokens)]), pos[None], ov[None])
    fresh = locator.start_logits(*args, q=session.last_q)
    cached = locator.start_logits(
      *args, **session.start_kwargs(cands), q=session.last_q,
    )
    torch.testing.assert_close(fresh, cached, rtol=1e-5, atol=1e-5)
    locator.early_exit_prob = 0.0
    coarse = locator.coarse_logits(*args, q=session.last_q)
    early = locator.start_logits(*args, q=session.last_q)
    torch.testing.assert_close(early, coarse)

  def test_v6_loss_backward_finite_with_force_include(self):
    torch.manual_seed(13)
    locator = create_locator(
      "v6", d_model=32, d=16, right_window=8, top_m=4, d_attn=16, n_heads=2,
    )
    pattern = [1, 2, 3, 4, 5]
    prompt = [1] * 16 + pattern + [9]
    tokens = prompt + pattern + [8]
    t = len(prompt)
    hidden = hidden_states(len(tokens) - 1)
    seg = torch.zeros(len(tokens) - 1, dtype=torch.long)
    x = locator(hidden, seg)
    q = locator.encode_query([h[t - 1 : t] for h in hidden], seg[t - 1 : t])
    losses = get_loss_fn("v6")(
      locator, x, tokens, t, [(t, 16, 16 + len(pattern))], q=q,
    )
    sum(losses.values()).backward()
    for name, param in locator.named_parameters():
      if param.grad is not None:
        self.assertTrue(param.grad.isfinite().all(), name)


  def test_v7_requires_single_candidate_to_beat_no_copy(self):
    v6 = create_locator("v6", **DIMS)
    v7 = create_locator("v7", **DIMS)
    logits = torch.tensor([0.34, 0.33, 0.33]).log()
    overlaps = torch.tensor([0, 0])
    self.assertEqual(v6.choose_start(logits, overlaps), 1)
    self.assertEqual(v7.choose_start(logits, overlaps), 0)


  def test_v7_loss_targets_only_labeled_start(self):
    torch.manual_seed(17)
    locator = create_locator(
      "v7", d_model=32, d=16, right_window=8, top_m=2, d_attn=16, n_heads=2,
    )
    pattern = [1, 2, 3, 4, 5]
    prompt = pattern * 2 + [9]
    tokens = prompt + pattern
    t = len(prompt)
    hidden = hidden_states(len(tokens) - 1)
    seg = torch.zeros(len(tokens) - 1, dtype=torch.long)
    x = locator(hidden, seg)
    q = locator.encode_query([h[t - 1 : t] for h in hidden], seg[t - 1 : t])
    session = locator.new_session(prompt, MIN_COPY)
    pos, ov = torch.tensor(session.candidates(1)).T
    left_idx = (pos == MIN_COPY).nonzero().item()
    coarse, fine = locator.forward_start(
      x, torch.tensor([t]), pos[None], ov[None], q=q,
      force_include=torch.tensor([left_idx]),
    )
    losses = get_loss_fn("v7")(
      locator, x, tokens, t, [(t, MIN_COPY, 2 * MIN_COPY)], q=q,
    )
    torch.testing.assert_close(
      losses["coarse"], -coarse.log_softmax(1)[0, left_idx + 1],
    )
    torch.testing.assert_close(
      losses["start"], -fine.log_softmax(1)[0, left_idx + 1],
    )

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
