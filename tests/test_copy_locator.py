import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copy_locator import (
  DEFAULT_L_BACKEND, DEFAULT_R_BACKEND, HIDDEN_LAYERS, L_BACKENDS, MIN_COPY,
  R_BACKENDS, CopyLocator, LLocator, RLocator, build_l_locator,
  build_r_locator, l_loss, r_loss,
)
from evo_infer.copy_locator.common import FeatureEncoder
from evo_infer.copy_locator.l_locator import AttnLLocator
from evo_infer.copy_locator.r_locator import (
  BLOCK_SIZE, CausalAttnRLocator, FullAttnRLocator, GDNRLocator,
  HazardRSession, TwoStageRLocator, summarize_blocks,
)
from evo_infer.copy_locator.r_locator.full_attn import TRAIN_WINDOWS
from evo_infer.copy_locator.r_locator.gdn import GDNBlock
from evo_infer.copy_locator.training import Anchors
from evo_infer.engine.engine import LLMEngine
from evo_infer.model.qwen import QwenForCausalLM
from evo_infer.params import Cache, Model, Params, Runtime, Scheduler
from train.copy_locator import train_r

DIMS = {"d_model": 32, "d": 16}
PATTERN = list(range(1, MIN_COPY + 1))

def hidden_states(length):
  return tuple(torch.randn(length, DIMS["d_model"]) for _ in HIDDEN_LAYERS)

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
    linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_hidden_layers=4,
  )

class LLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)

  def test_encoders_and_independent_query_encoder(self):
    locator = LLocator(**DIMS)
    hidden = hidden_states(6)
    x = locator(hidden)
    self.assertEqual(x.shape, (6, DIMS["d"]))
    q = locator.encode_query(hidden)
    torch.testing.assert_close(q, locator.query_encoder(hidden))
    self.assertFalse(torch.allclose(q, x))
    params = dict(locator.named_parameters())
    for name, param in locator.query_encoder.named_parameters():
      self.assertNotEqual(param.data_ptr(), params[name].data_ptr(), name)

  def test_project_qkv_rotates_by_position(self):
    locator = LLocator(**DIMS)
    x = torch.randn(7, DIMS["d"])
    shape = (7, locator.n_heads, locator.d // locator.n_heads)
    q, k, v = locator.project_qkv(x, start_pos=3)
    self.assertEqual(q.shape, shape)
    self.assertEqual(k.shape, shape)
    self.assertEqual(v.shape, shape)
    q0, k0, _ = locator.project_qkv(x, start_pos=0)
    self.assertFalse(torch.allclose(q, q0))
    self.assertFalse(torch.allclose(k, k0))

  def test_forward_start_masks_invalid_candidates(self):
    locator = LLocator(**DIMS)
    x = torch.randn(12, DIMS["d"])
    visible = x.new_tensor([12], dtype=torch.long)
    positions = x.new_tensor([[0, 2, -1]], dtype=torch.long)
    overlaps = x.new_tensor([[0, 1, 0]], dtype=torch.long)
    coarse, fine = locator.forward_start(
      x, visible, positions, overlaps, force_include=torch.tensor([1]),
    )
    self.assertEqual(coarse.shape, (1, 3))
    self.assertEqual(fine.shape, (1, 3))
    self.assertEqual(coarse[0, 2].item(), -torch.inf)
    self.assertTrue(fine[0, 1].isfinite())
    empty, _ = locator.forward_start(
      x, visible, positions[:, :0], overlaps[:, :0],
    )
    self.assertEqual(empty.shape, (1, 0))

  def test_locate_threshold_and_candidates(self):
    locator = LLocator(**DIMS)
    x = torch.randn(12, DIMS["d"])
    candidates = [(0, 0), (2, 1), (5, 0)]
    self.assertIsNone(locator.locate(x, []))
    self.assertIsNone(locator.locate(x, candidates, min_start_prob=1.01))
    with patch.object(locator, "choose_start", return_value=0):
      self.assertIsNone(locator.locate(x, candidates))
    with patch.object(locator, "choose_start", return_value=2):
      found = locator.locate(x, candidates)
    self.assertIn(found, [pos for pos, _ in candidates])

  def test_choose_start_uses_threshold(self):
    locator = LLocator(**DIMS)
    overlaps = torch.tensor([0, 0])
    logits = torch.tensor([-0.2, 0.2])
    self.assertEqual(locator.choose_start(logits, overlaps), 2)
    self.assertEqual(
      locator.choose_start(logits, overlaps, min_start_prob=0.6), 0,
    )

  def test_session_commit_and_locate(self):
    locator = LLocator(**DIMS).eval()
    prompt = PATTERN * 3
    extra = PATTERN + [9]
    tokens = prompt + extra
    hidden = hidden_states(len(tokens))
    session = locator.new_session(prompt, len(extra) + 1)
    for end in (len(prompt), len(tokens)):
      start = session.visible
      session.commit(tokens[start:end], [h[start:end] for h in hidden])
    self.assertEqual(session.visible, len(tokens))
    x = locator(hidden)
    torch.testing.assert_close(session.x[:len(tokens)], x)
    q = locator.encode_query([h[-1:] for h in hidden])
    torch.testing.assert_close(session.last_q, q)
    q_rot, k_rot, v = locator.project_qkv(x)
    torch.testing.assert_close(session.q_rot[:len(tokens)], q_rot)
    torch.testing.assert_close(session.k_rot[:len(tokens)], k_rot)
    torch.testing.assert_close(session.v[:len(tokens)], v)
    candidates = session.index.candidates(tokens[-2])
    self.assertTrue(candidates)
    expected = locator.locate(
      session.x[:len(tokens)], candidates, q=session.last_q,
    )
    self.assertEqual(session.locate(tokens[-2]), expected)
    self.assertIsNone(session.locate(99))

  def test_loss_backward_reaches_both_encoders(self):
    locator = LLocator(**DIMS)
    prompt = PATTERN * 4
    tokens = prompt + PATTERN + [9]
    t = len(prompt)
    anchors = [(t, 0, MIN_COPY), (t + 1, -1, -1)]
    hidden = hidden_states(len(tokens) - 1)
    x = locator(hidden)
    idx = [anchor[0] - 1 for anchor in anchors]
    q = locator.encode_query([h[idx] for h in hidden])
    losses = l_loss(locator, x, tokens, t, anchors, q=q)
    self.assertCountEqual(losses, ("coarse", "start"))
    for loss in losses.values():
      self.assertTrue(loss.isfinite())
      self.assertGreater(loss.item(), 0.)
    sum(losses.values()).backward()
    for name, param in locator.named_parameters():
      if param.grad is not None:
        self.assertTrue(param.grad.isfinite().all(), name)
    for name, param in locator.named_parameters():
      if name.startswith(("projs.", "query_encoder.projs.")):
        self.assertGreater(param.grad.abs().sum().item(), 0., name)
    norm = locator.query_encoder.out_norm.weight.grad
    self.assertGreater(norm.abs().sum().item(), 0.)

class RLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)

  def test_predict_end_greedy_and_throughput(self):
    locator = RLocator(**DIMS)
    head = locator.end_head
    x = torch.zeros(2 * BLOCK_SIZE, DIMS["d"])
    visible, left = torch.tensor([len(x)]), torch.tensor([3])
    short_end, long_end = left + MIN_COPY, left + 20
    block_scores = torch.tensor([[0.98, 0.02]]).log()
    scores = torch.full((2, BLOCK_SIZE), -torch.inf)
    scores[0, short_end.item() - 1] = torch.tensor(0.8).log()
    scores[0, long_end.item() - 1] = torch.tensor(0.2).log()
    scores[1, -1] = 0.

    def end_tokens(h, visible, left, blocks, prefix):
      return scores[blocks]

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
    locator.end_cost_ratio = None
    with (
      patch.object(head, "end_blocks", return_value=(block_scores, ())),
      patch.object(head, "end_tokens", side_effect=end_tokens),
    ):
      greedy = locator.predict_end(x, visible, left)
    self.assertEqual(greedy.item(), short_end.item())

  def test_locate_returns_one_based_end(self):
    locator = RLocator(**DIMS).eval()
    x = torch.randn(2 * BLOCK_SIZE, DIMS["d"])
    right = locator.locate(x, 0)
    self.assertIsInstance(right, int)
    self.assertGreaterEqual(right, MIN_COPY)
    self.assertLessEqual(right, len(x))
    visible = x.new_tensor([len(x)], dtype=torch.long)
    left = x.new_tensor([0], dtype=torch.long)
    expected = locator.predict_end(x, visible, left).item()
    self.assertEqual(right, expected)

  def test_session_commit_and_locate(self):
    locator = RLocator(**DIMS).eval()
    prompt = list(range(1, BLOCK_SIZE + 2))
    hidden = hidden_states(len(prompt))
    session = locator.new_session(prompt, 4)
    session.commit(prompt, hidden)
    self.assertEqual(session.visible, len(prompt))
    x = locator(hidden)
    torch.testing.assert_close(session.x[:len(prompt)], x)
    sums, maxes = summarize_blocks(x)
    cached_sums, cached_maxes = session.end_cache.summaries(session.visible)
    torch.testing.assert_close(cached_sums, sums)
    torch.testing.assert_close(cached_maxes, maxes)
    self.assertEqual(session.locate(0), locator.locate(x, 0))

  def test_session_with_span_features(self):
    locator = RLocator(d_span=8, **DIMS).eval()
    prompt = list(range(1, BLOCK_SIZE + 2))
    session = locator.new_session(prompt, 0)
    session.commit(prompt, hidden_states(len(prompt)))
    self.assertEqual(
      session.end_cache.features.shape, (len(prompt), 8),
    )
    self.assertEqual(session.locate(0), locator.locate(session.x, 0))

  def test_loss_on_positive_anchors_only(self):
    locator = RLocator(**DIMS)
    tokens = [i % 7 for i in range(96)]
    anchors = [(90, 8, 40), (85, 2, 30), (91, -1, -1)]
    hidden = hidden_states(len(tokens))
    x = locator(hidden)
    losses = r_loss(locator, x, anchors)
    self.assertCountEqual(losses, ("end_block", "end_tok"))
    for loss in losses.values():
      self.assertTrue(loss.isfinite())
      self.assertGreater(loss.item(), 0.)
    torch.testing.assert_close(
      r_loss(locator, x[:90], anchors), losses,
    )
    sum(losses.values()).backward()
    for name, param in locator.end_head.named_parameters():
      self.assertIsNotNone(param.grad, name)
      self.assertTrue(param.grad.isfinite().all(), name)
    self.assertGreater(
      locator.end_head.mlp_r_chunk.gate.weight.grad.abs().sum().item(), 0.,
    )
    negatives = r_loss(locator, x, [(91, -1, -1)])
    for loss in negatives.values():
      self.assertEqual(loss.item(), 0.)
      self.assertFalse(loss.requires_grad)

class FullAttnRLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)
    self.kwargs = dict(DIMS, window=32)

  def build(self):
    return build_r_locator("full_attn", **self.kwargs)

  def test_build_and_session_propose(self):
    locator = self.build()
    self.assertIsInstance(locator, FullAttnRLocator)
    self.assertTrue(locator.use_query_encoder)
    self.assertEqual(locator.anchor_batch_size, 16)
    self.assertEqual(locator.window, 32)
    prompt = PATTERN * 3
    tokens = prompt + PATTERN + [9]
    hidden = hidden_states(len(tokens))
    session = locator.new_session(prompt, len(tokens) - len(prompt))
    session.commit(tokens, hidden)
    self.assertEqual(session.visible, len(tokens))
    x = locator(hidden)
    q = locator.encode_query([h[-1:] for h in hidden])
    torch.testing.assert_close(session.x[:len(tokens)], x)
    torch.testing.assert_close(session.last_q, q)
    left = 4
    expected = locator.locate(x, left, q=q)
    self.assertEqual(session.locate(left), expected)
    self.assertGreaterEqual(expected, left + locator.min_copy)
    self.assertLessEqual(expected, len(tokens))
    composed = CopyLocator(**DIMS, r_backend="full_attn")
    self.assertIsInstance(composed.r_locator, FullAttnRLocator)
    session = composed.new_session(prompt, len(tokens) - len(prompt))
    session.commit(tokens, hidden)
    with (
      patch.object(session.l_session, "locate", return_value=4),
      patch.object(session.r_session, "locate", return_value=12),
    ):
      self.assertEqual(session.locate(tokens[-1]), (4, 12))
      self.assertEqual(
        session.propose(tokens, tokens[-1], 20), tokens[4:12],
      )

  def test_window_switch_and_overflow_slot(self):
    locator = self.build()
    length = 64
    x = torch.randn(length, DIMS["d"])
    visible = x.new_tensor([length] * 3, dtype=torch.long)
    left = x.new_tensor([0, 40, 56], dtype=torch.long)
    span = visible - left
    for window in (8, 16, 32):
      cap = torch.minimum(span, torch.full_like(span, window))
      logits, got_m, overflow = locator.forward_window(
        x, visible, left, windows=window,
      )
      torch.testing.assert_close(got_m, cap)
      torch.testing.assert_close(overflow, span > window)
      self.assertEqual(logits.shape, (3, window + 2))
      torch.testing.assert_close(logits[:, -1].isfinite(), span > window)
      for ratio in (None, 0.0023):
        locator.end_cost_ratio = ratio
        ends = locator.predict_end(x, visible, left, window=window)
        self.assertTrue((ends >= left + locator.min_copy).all())
        self.assertTrue((ends <= left + cap).all())
    locator.end_cost_ratio = 0.0023

  def test_eval_loss_prefix_invariance(self):
    locator = self.build()
    locator.eval()
    anchors = [(90, 8, 40), (85, 2, 30)]
    x = torch.randn(96, DIMS["d"], requires_grad=True)
    loss = r_loss(locator, x, anchors)["end"]
    prefix = r_loss(locator, x[:90], anchors)["end"]
    torch.testing.assert_close(prefix, loss)
    loss.backward()
    self.assertEqual(x.grad[90:].abs().sum().item(), 0.)
    self.assertGreater(x.grad[:90].abs().sum().item(), 0.)

  def test_train_loss_windows_and_training_loops(self):
    torch.manual_seed(11)
    locator = build_r_locator("full_attn", **DIMS)
    self.assertEqual(locator.train_windows, TRAIN_WINDOWS)
    self.assertEqual(locator.window, 512)
    self.assertEqual(locator.n_heads, 8)
    tokens = [i % 7 for i in range(600)]
    anchors = [(600, 4, 560), (90, 80, 90)]
    hidden = hidden_states(len(tokens))
    x = locator(hidden)
    idx = [t - 1 for t, _, _ in anchors]
    q = locator.encode_query([h[idx] for h in hidden])
    losses = locator.loss(x, anchors, q=q)
    self.assertCountEqual(losses, ["end"])
    self.assertTrue(losses["end"].isfinite())
    losses["end"].backward()
    modules = {
      "encoder": locator.projs, "query": locator.query_encoder,
      "block": locator.block, "stop": locator.stop_head,
      "overflow": locator.overflow_head,
    }
    for name, module in modules.items():
      grads = [p.grad for p in module.parameters()]
      self.assertTrue(all(g is not None for g in grads), name)
      total = sum(g.abs().sum().item() for g in grads)
      self.assertGreater(total, 0., name)
      for grad in grads:
        self.assertTrue(grad.isfinite().all(), name)
    self.assertGreater(locator.x_eos.grad.abs().sum().item(), 0.)
    x = locator(hidden)
    q = locator.encode_query([h[idx] for h in hidden])
    totals = train_r.backward_r(locator, x, anchors, len(anchors), 1, q=q)
    self.assertEqual(list(totals), ["end"])
    self.assertGreater(float(totals["end"]), 0.)
    self.assertGreater(
      locator.query_encoder.projs[0].weight.grad.abs().sum(), 0.,
    )

    def source(ids=None):
      return hidden

    with patch(
      "train.copy_locator.train_r.sample_anchors",
      return_value=(tokens, anchors),
    ):
      counts = train_r.eval_r(locator, [({}, source)], 32)["data"]
    self.assertEqual(counts["anchors"], len(anchors))
    self.assertEqual(counts["positive"], len(anchors))
    self.assertGreater(counts["loss"], 0.)

class HazardBackendChecks:
  backend = None

  def setUp(self):
    torch.manual_seed(7)

  def build(self, **kwargs):
    return build_r_locator(self.backend, **DIMS, **kwargs)

  def test_build_and_session_propose(self):
    locator = self.build()
    self.assertTrue(locator.use_query_encoder)
    self.assertEqual(locator.anchor_batch_size, 16)
    prompt = PATTERN * 3
    tokens = prompt + PATTERN + [9]
    hidden = hidden_states(len(tokens))
    session = locator.new_session(prompt, len(tokens) - len(prompt))
    self.assertIsInstance(session, HazardRSession)
    session.commit(tokens, hidden)
    self.assertEqual(session.visible, len(tokens))
    x = locator(hidden)
    q = locator.encode_query([h[-1:] for h in hidden])
    torch.testing.assert_close(session.x[:len(tokens)], x)
    torch.testing.assert_close(session.last_q, q)
    left = 4
    expected = locator.locate(x, left, q=q)
    self.assertEqual(session.locate(left), expected)
    self.assertGreaterEqual(expected, left + locator.min_copy)
    self.assertLessEqual(expected, len(tokens))
    composed = CopyLocator(**DIMS, r_backend=self.backend)
    self.assertIsInstance(composed.r_locator, type(locator))
    session = composed.new_session(prompt, len(tokens) - len(prompt))
    session.commit(tokens, hidden)
    with (
      patch.object(session.l_session, "locate", return_value=4),
      patch.object(session.r_session, "locate", return_value=12),
    ):
      self.assertEqual(session.locate(tokens[-1]), (4, 12))
      self.assertEqual(
        session.propose(tokens, tokens[-1], 20), tokens[4:12],
      )

  def test_causal_prefix_invariance(self):
    locator = self.build()
    locator.eval()
    anchors = [(90, 8, 40), (85, 2, 30)]
    x = torch.randn(96, DIMS["d"], requires_grad=True)
    loss = r_loss(locator, x, anchors)["end"]
    prefix = r_loss(locator, x[:90], anchors)["end"]
    torch.testing.assert_close(prefix, loss)
    loss.backward()
    self.assertEqual(x.grad[90:].abs().sum().item(), 0.)
    self.assertGreater(x.grad[:90].abs().sum().item(), 0.)

  def test_streaming_matches_predict_end(self):
    locator = self.build(scan_chunk=4, early_stop_eps=0.0).eval()
    x = torch.randn(64, DIMS["d"])
    visible = x.new_tensor([64, 50], dtype=torch.long)
    left = x.new_tensor([0, 10], dtype=torch.long)
    ends = locator.predict_end(x, visible, left)
    self.assertEqual(locator.locate(x, 0), ends[0].item())
    self.assertEqual(locator.locate(x[:50], 10), ends[1].item())

  def test_train_loss_and_training_loops(self):
    torch.manual_seed(11)
    locator = self.build()
    tokens = [i % 7 for i in range(120)]
    anchors = [(120, 4, 80), (90, 30, 90)]
    hidden = hidden_states(len(tokens))
    x = locator(hidden)
    idx = [t - 1 for t, _, _ in anchors]
    q = locator.encode_query([h[idx] for h in hidden])
    losses = locator.loss(x, anchors, q=q)
    self.assertCountEqual(losses, ["end"])
    self.assertTrue(losses["end"].isfinite())
    losses["end"].backward()
    modules = {
      "encoder": locator.projs, "query": locator.query_encoder,
      "block": locator.block, "stop": locator.stop_head,
    }
    for name, module in modules.items():
      grads = [p.grad for p in module.parameters()]
      self.assertTrue(all(g is not None for g in grads), name)
      total = sum(g.abs().sum().item() for g in grads)
      self.assertGreater(total, 0., name)
      for grad in grads:
        self.assertTrue(grad.isfinite().all(), name)
    x = locator(hidden)
    q = locator.encode_query([h[idx] for h in hidden])
    totals = train_r.backward_r(locator, x, anchors, len(anchors), 1, q=q)
    self.assertEqual(list(totals), ["end"])
    self.assertGreater(float(totals["end"]), 0.)
    self.assertGreater(
      locator.query_encoder.projs[0].weight.grad.abs().sum(), 0.,
    )

    def source(ids=None):
      return hidden

    with patch(
      "train.copy_locator.train_r.sample_anchors",
      return_value=(tokens, anchors),
    ):
      counts = train_r.eval_r(locator, [({}, source)], 32)["data"]
    self.assertEqual(counts["anchors"], len(anchors))
    self.assertEqual(counts["positive"], len(anchors))
    self.assertGreater(counts["loss"], 0.)

class CausalAttnRLocatorTest(HazardBackendChecks, unittest.TestCase):
  backend = "causal_attn"

  def test_build_returns_backend(self):
    self.assertIsInstance(self.build(), CausalAttnRLocator)
    self.assertEqual(self.build().n_heads, 8)
    with self.assertRaises(AssertionError):
      self.build(max_scan=MIN_COPY - 1)

  def test_early_stop_hits_sharp_peak(self):
    locator = self.build(scan_chunk=4).eval()
    locator.end_cost_ratio = None
    x = torch.randn(40, DIMS["d"])
    peak = 12
    state = {"start": 0}

    def sharp(feat):
      n = feat.size(-2)
      vals = feat.new_full((n,), -20.0)
      offs = torch.arange(state["start"], state["start"] + n)
      vals[offs == peak] = 20.0
      state["start"] += n
      return vals.reshape(*feat.shape[:-1], 1)

    with patch.object(locator.stop_head, "forward", side_effect=sharp):
      self.assertEqual(locator.locate(x, 0), peak)
    self.assertLess(state["start"], len(x))

class GDNRLocatorTest(HazardBackendChecks, unittest.TestCase):
  backend = "gdn"

  def test_block_streaming_matches_full(self):
    torch.manual_seed(3)
    block = GDNBlock(DIMS["d"], 4).eval()
    states = torch.randn(12, DIMS["d"])
    with torch.no_grad():
      full, conv, recur = block.forward_seq(states, chunked=True)
      outs, conv_state, recur_state = [], None, None
      for start in range(0, len(states), 4):
        out, conv_state, recur_state = block.forward_seq(
          states[start : start + 4], conv_state=conv_state,
          recur_state=recur_state, chunked=True,
        )
        outs.append(out)
      streamed = torch.cat(outs)
    torch.testing.assert_close(streamed, full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(conv_state, conv)
    torch.testing.assert_close(recur_state, recur, atol=1e-4, rtol=1e-4)

class CopyLocatorCompositionTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)
    self.locator = CopyLocator(**DIMS)
    self.l_locator = self.locator.l_locator
    self.r_locator = self.locator.r_locator

  def tokens(self):
    prompt = PATTERN * 3
    return prompt, prompt + PATTERN + [9]

  def test_composition_matches_standalone_sessions(self):
    prompt, tokens = self.tokens()
    hidden = hidden_states(len(tokens))
    extra = len(tokens) - len(prompt)
    session = self.locator.new_session(prompt, extra)
    l_ref = self.l_locator.new_session(prompt, extra)
    r_ref = self.r_locator.new_session(prompt, extra)
    self.assertEqual(session.min_copy, self.l_locator.min_copy)
    session.commit(tokens, hidden)
    l_ref.commit(tokens, hidden)
    r_ref.commit(tokens, hidden)
    torch.testing.assert_close(session.l_session.x, l_ref.x)
    torch.testing.assert_close(session.r_session.x, r_ref.x)
    self.assertEqual(session.l_session.visible, l_ref.visible)
    self.assertEqual(session.r_session.visible, r_ref.visible)
    left = l_ref.locate(tokens[-1])
    expected = None if left is None else (left, r_ref.locate(left))
    self.assertEqual(session.locate(tokens[-1]), expected)

  def test_composition_locate_and_propose_use_both_heads(self):
    prompt, tokens = self.tokens()
    session = self.locator.new_session(prompt, len(tokens) - len(prompt))
    session.commit(tokens, hidden_states(len(tokens)))
    with (
      patch.object(session.l_session, "locate", return_value=4),
      patch.object(session.r_session, "locate", return_value=12),
    ):
      self.assertEqual(session.locate(tokens[-1]), (4, 12))
      self.assertEqual(
        session.propose(tokens, tokens[-1], 20), tokens[4:12],
      )
      self.assertEqual(session.propose(tokens, tokens[-1], 4), [])
      self.assertEqual(
        session.propose(tokens, tokens[-1], self.locator.min_copy),
        tokens[4:4 + self.locator.min_copy],
      )
    with patch.object(session.l_session, "locate", return_value=None):
      self.assertIsNone(session.locate(tokens[-1]))
      self.assertEqual(session.propose(tokens, tokens[-1], 20), [])

  def test_short_session_never_proposes(self):
    prompt = PATTERN[:3]
    session = self.locator.new_session(prompt, 8)
    session.commit(prompt, hidden_states(len(prompt)))
    self.assertEqual(session.propose(prompt, PATTERN[0], 8), [])

  def test_engine_matches_ar(self):
    torch.manual_seed(23)
    cfg = model_cfg()
    model = QwenForCausalLM(cfg).bfloat16().eval()
    params = Params(
      runtime=Runtime(device="cpu"),
      scheduler=Scheduler(max_num_seqs=2, max_num_batched_tokens=32),
      cache=Cache(block_size=4),
      model=cfg,
    )
    prompts = [[1] * 12 + [2, 3], [4, 5, 6]]
    count = 12
    with patch(
      "evo_infer.engine.engine.auto_num_blocks", return_value=64,
    ):
      expected = LLMEngine(model, params).generate(prompts, count)
      with patch("evo_infer.copy_locator.HIDDEN_LAYERS", (0, 1, 2, 3)):
        locator = CopyLocator(
          d_model=cfg.hidden_size, d=16, min_copy=MIN_COPY,
        ).eval()
        actual = LLMEngine(model, params, copy=locator).generate(
          prompts, count,
        )
    self.assertEqual(actual, expected)

class BackendRegistryTest(unittest.TestCase):
  def test_defaults_and_registry(self):
    self.assertEqual(L_BACKENDS, {"attn": AttnLLocator})
    self.assertEqual(R_BACKENDS, {
      "two_stage": TwoStageRLocator, "full_attn": FullAttnRLocator,
      "causal_attn": CausalAttnRLocator, "gdn": GDNRLocator,
    })
    self.assertEqual(DEFAULT_L_BACKEND, "attn")
    self.assertEqual(DEFAULT_R_BACKEND, "two_stage")
    self.assertIsInstance(build_l_locator(**DIMS), AttnLLocator)
    self.assertIsInstance(build_r_locator(**DIMS), TwoStageRLocator)
    self.assertIsInstance(
      build_l_locator("attn", **DIMS), L_BACKENDS[DEFAULT_L_BACKEND],
    )
    self.assertIsInstance(
      build_r_locator("two_stage", **DIMS), R_BACKENDS[DEFAULT_R_BACKEND],
    )
    self.assertIsInstance(
      build_r_locator("full_attn", **DIMS), FullAttnRLocator,
    )
    self.assertIsInstance(
      build_r_locator("causal_attn", **DIMS), CausalAttnRLocator,
    )
    self.assertIsInstance(build_r_locator("gdn", **DIMS), GDNRLocator)

  def test_unknown_backends_are_rejected(self):
    with self.assertRaises(AssertionError):
      build_l_locator("missing")
    with self.assertRaises(AssertionError):
      build_r_locator("missing")

  def test_copy_locator_dispatches_backends(self):
    locator = CopyLocator(
      **DIMS, l_backend="attn", r_backend="two_stage",
    )
    self.assertIsInstance(locator.l_locator, AttnLLocator)
    self.assertIsInstance(locator.r_locator, TwoStageRLocator)
    self.assertTrue(locator.l_locator.use_query_encoder)
    self.assertFalse(locator.r_locator.use_query_encoder)
    self.assertIsNone(locator.r_locator.encode_query(None))
    with self.assertRaises(AssertionError):
      CopyLocator(**DIMS, l_backend="missing")
    with self.assertRaises(AssertionError):
      CopyLocator(**DIMS, r_backend="missing")

class TinyRLocator(FeatureEncoder):
  use_query_encoder = False

  def __init__(self, d_model=32, d=16, min_copy=MIN_COPY):
    super().__init__(d_model, d)
    self.min_copy = min_copy
    self.head = nn.Linear(d, 1)

  def prepare_eval(self, x):
    return self.head(x).squeeze(-1)

  def predict_end(self, x, visible, left, cache=None, q=None):
    assert q is None
    assert cache is not None
    return (left + self.min_copy).clamp_max(visible)

  def loss(self, x, anchors, *, q=None):
    assert q is None
    batch = Anchors(x, anchors)
    _, left, right = batch.ends()
    if not len(left):
      return {"custom": x.new_zeros(())}
    scores = self.prepare_eval(x)
    picked = scores.gather(0, (right - 1).clamp_min(0))
    target = (right - left).to(picked.dtype)
    return {"custom": F.smooth_l1_loss(picked, target)}

class DecoupledRBackendTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)
    self.locator = TinyRLocator()
    length = 2 * BLOCK_SIZE
    self.tokens = list(range(1, length + 1))
    self.anchors = [(length - 1, 0, BLOCK_SIZE), (length - 2, 4, 20)]
    self.hidden = tuple(
      torch.randn(length - 1, DIMS["d_model"]) for _ in HIDDEN_LAYERS
    )

  def test_eval_r_without_end_head(self):
    self.assertFalse(hasattr(self.locator, "end_head"))
    hidden = self.hidden

    def source(ids=None):
      return hidden

    with patch(
      "train.copy_locator.train_r.sample_anchors",
      return_value=(self.tokens, self.anchors),
    ):
      counts = train_r.eval_r(self.locator, [({}, source)], 32)["data"]
    self.assertEqual(counts["anchors"], len(self.anchors))
    self.assertEqual(counts["positive"], len(self.anchors))
    self.assertGreater(counts["loss"], 0.)

  def test_backward_r_uses_backend_loss(self):
    x = self.locator(self.hidden)
    totals = train_r.backward_r(
      self.locator, x, self.anchors, len(self.anchors), 1,
    )
    self.assertEqual(list(totals), ["custom"])
    self.assertTrue(totals["custom"].isfinite())
    grad = self.locator.head.weight.grad
    self.assertIsNotNone(grad)
    self.assertGreater(grad.abs().sum().item(), 0.)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
