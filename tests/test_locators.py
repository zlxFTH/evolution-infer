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

from evo_infer.engine.drafter import CopyLocatorDrafter
from evo_infer.l_locator import (
  COARSE_WINDOW, DEFAULT_L_BACKEND, HIDDEN_LAYERS, L_BACKENDS, LLocator,
  MIN_COPY, N_HEADS, RIGHT_WINDOW, TOP_M, AttnLLocator, build_l_locator,
)
from evo_infer.l_locator.training import Labels
from evo_infer.params import Model, Params, RLocator as RParams, Spec
from evo_infer.r_locator import HazardRSession, RLocator
from evo_infer.utils.encoder import FeatureEncoder
from evo_infer.utils.gdn import GDN
from train.r_locator import train as train_r

DIMS = {"d_model": 32, "d": 16}
PATTERN = list(range(1, MIN_COPY + 1))

def make_l(**overrides):
  kw = dict(
    d_model=32, d=16, min_copy=MIN_COPY, coarse_window=COARSE_WINDOW,
    right_window=RIGHT_WINDOW, top_m=TOP_M, n_heads=N_HEADS,
  ) | overrides
  return build_l_locator("attn", **kw)

def make_r(**overrides):
  d_model = overrides.pop("d_model", 32)
  d = overrides.pop("d", 16)
  min_copy = overrides.pop("min_copy", MIN_COPY)
  params = Params(
    model=Model(hidden_size=d_model),
    spec=Spec(locator_dim=d, min_copy=min_copy),
    r_locator=RParams(**overrides),
  )
  return RLocator(params)

def hidden_states(length):
  return tuple(torch.randn(length, DIMS["d_model"]) for _ in HIDDEN_LAYERS)

class LLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)

  def test_encoders_and_independent_query_encoder(self):
    locator = make_l()
    hidden = hidden_states(6)
    x = locator.encode_src(hidden)
    self.assertEqual(x.shape, (6, DIMS["d"]))
    q = locator.encode_query(hidden)
    torch.testing.assert_close(q, locator.query_encoder(hidden))
    self.assertFalse(torch.allclose(q, x))
    params = dict(locator.src_encoder.named_parameters())
    for name, param in locator.query_encoder.named_parameters():
      self.assertNotEqual(param.data_ptr(), params[name].data_ptr(), name)

  def test_project_qkv_rotates_by_position(self):
    locator = make_l()
    x = torch.randn(7, DIMS["d"])
    shape = (7, locator.n_heads, locator.d // locator.n_heads)
    q, k, v = locator.project_qkv(x, 3)
    self.assertEqual(q.shape, shape)
    self.assertEqual(k.shape, shape)
    self.assertEqual(v.shape, shape)
    q0, k0, _ = locator.project_qkv(x, 0)
    self.assertFalse(torch.allclose(q, q0))
    self.assertFalse(torch.allclose(k, k0))

  def test_forward_start_masks_invalid_candidates(self):
    locator = make_l()
    x = torch.randn(12, DIMS["d"])
    q = torch.randn(1, DIMS["d"])
    t = x.new_tensor([12], dtype=torch.long)
    positions = x.new_tensor([[0, 2, -1]], dtype=torch.long)
    overlaps = x.new_tensor([[0, 1, 0]], dtype=torch.long)
    coarse, fine = locator.forward_start(
      x, t, positions, overlaps, None, q, torch.tensor([1]),
    )
    self.assertEqual(coarse.shape, (1, 3))
    self.assertEqual(fine.shape, (1, 3))
    self.assertEqual(coarse[0, 2].item(), -torch.inf)
    self.assertTrue(fine[0, 1].isfinite())
    empty, _ = locator.forward_start(
      x, t, positions[:, :0], overlaps[:, :0], None, q, None,
    )
    self.assertEqual(empty.shape, (1, 0))

  def test_locate_threshold_and_candidates(self):
    locator = make_l()
    x = torch.randn(12, DIMS["d"])
    q = torch.randn(1, DIMS["d"])
    candidates = [(0, 0), (2, 1), (5, 0)]
    self.assertIsNone(locator.locate(x, [], None, q, None, None))
    self.assertIsNone(locator.locate(x, candidates, None, q, None, 1.01))
    with patch.object(locator, "choose_start", return_value=0):
      self.assertIsNone(locator.locate(x, candidates, None, q, None, None))
    with patch.object(locator, "choose_start", return_value=2):
      found = locator.locate(x, candidates, None, q, None, None)
    self.assertIn(found, [pos for pos, _ in candidates])

  def test_choose_start_uses_threshold(self):
    locator = make_l()
    overlaps = torch.tensor([0, 0])
    logits = torch.tensor([-0.2, 0.2])
    self.assertEqual(locator.choose_start(logits, overlaps, None), 2)
    self.assertEqual(locator.choose_start(logits, overlaps, 0.6), 0)

  def test_session_commit_and_locate(self):
    locator = make_l().eval()
    prompt = PATTERN * 3
    extra = PATTERN + [9]
    tokens = prompt + extra
    hidden = hidden_states(len(tokens))
    session = locator.new_session(prompt, len(extra) + 1, None)
    for end in (len(prompt), len(tokens)):
      start = session.t
      session.commit(tokens[start:end], [h[start:end] for h in hidden])
    self.assertEqual(session.t, len(tokens))
    x = locator.encode_src(hidden)
    torch.testing.assert_close(session.x[:len(tokens)], x)
    q = locator.encode_query([h[-1:] for h in hidden])
    torch.testing.assert_close(session.last_q, q)
    q_rot, k_rot, v = locator.project_qkv(x, 0)
    torch.testing.assert_close(session.q_rot[:len(tokens)], q_rot)
    torch.testing.assert_close(session.k_rot[:len(tokens)], k_rot)
    torch.testing.assert_close(session.v[:len(tokens)], v)
    candidates = session.index.candidates(tokens[-2])
    self.assertTrue(candidates)
    expected = locator.locate(
      session.x[:len(tokens)], candidates, None, session.last_q, None, None,
    )
    self.assertEqual(session.locate(tokens[-2]), expected)
    self.assertIsNone(session.locate(99))

  def test_loss_backward_reaches_both_encoders(self):
    locator = make_l()
    prompt = PATTERN * 4
    tokens = prompt + PATTERN + [9]
    t = len(prompt)
    labels = [(t, 0, MIN_COPY), (t + 1, -1, -1)]
    hidden = hidden_states(len(tokens) - 1)
    x = locator.encode_src(hidden)
    idx = [y[0] - 1 for y in labels]
    q = locator.encode_query([h[idx] for h in hidden])
    losses = locator.loss(x, tokens, t, labels, q, None)
    self.assertCountEqual(losses, ("coarse", "start"))
    for loss in losses.values():
      self.assertTrue(loss.isfinite())
      self.assertGreater(loss.item(), 0.)
    sum(losses.values()).backward()
    for name, param in locator.named_parameters():
      if param.grad is not None:
        self.assertTrue(param.grad.isfinite().all(), name)
    for name, param in locator.named_parameters():
      if name.startswith(("src_encoder.projs.", "query_encoder.projs.")):
        self.assertGreater(param.grad.abs().sum().item(), 0., name)
    norm = locator.query_encoder.out_norm.weight.grad
    self.assertGreater(norm.abs().sum().item(), 0.)

class RLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)

  def test_build_and_session_propose(self):
    locator = make_r()
    self.assertIsInstance(locator, RLocator)
    self.assertEqual(locator.params.r_locator.label_batch_size, 16)
    prompt = PATTERN * 3
    tokens = prompt + PATTERN + [9]
    hidden = hidden_states(len(tokens))
    session = locator.new_session(prompt, len(tokens) - len(prompt))
    self.assertIsInstance(session, HazardRSession)
    session.commit(tokens, hidden)
    self.assertEqual(session.t, len(tokens))
    x = locator.encode_src(hidden)
    q = locator.encode_query([h[-1:] for h in hidden])
    torch.testing.assert_close(session.x[:len(tokens)], x)
    torch.testing.assert_close(session.last_q, q)
    l = 4
    expected = locator.locate(x, l, q)
    self.assertEqual(session.locate(l), expected)
    self.assertGreaterEqual(expected, l + locator.params.spec.min_copy)
    self.assertLessEqual(expected, len(tokens))
    drafter = CopyLocatorDrafter(make_l(), locator)
    self.assertIsInstance(drafter.r_locator, RLocator)

  def test_causal_prefix_invariance(self):
    locator = make_r().eval()
    labels = [(90, 8, 40), (85, 2, 30)]
    x = torch.randn(96, DIMS["d"], requires_grad=True)
    q = torch.randn(len(labels), DIMS["d"])
    loss = locator.loss(x, labels, q)["end"]
    prefix = locator.loss(x[:90], labels, q)["end"]
    torch.testing.assert_close(prefix, loss)
    loss.backward()
    self.assertEqual(x.grad[90:].abs().sum().item(), 0.)
    self.assertGreater(x.grad[:90].abs().sum().item(), 0.)

  def test_streaming_matches_forward_scores(self):
    locator = make_r(scan_chunk=4).eval()
    min_copy = locator.params.spec.min_copy
    x = torch.randn(64, DIMS["d"])
    q = torch.randn(2, DIMS["d"])
    for i, (t, l) in enumerate(((64, 0), (50, 10))):
      s = locator.forward_scores(x, l, t, q[i : i + 1])[min_copy:]
      hits = (s > 0.0).nonzero()
      expected = l + min_copy + hits[0].item() if hits.numel() else t
      self.assertEqual(locator.locate(x[:t], l, q[i : i + 1]), expected)

  def test_early_stop_hits_sharp_peak(self):
    locator = make_r(scan_chunk=4).eval()
    x = torch.randn(40, DIMS["d"])
    q = torch.randn(1, DIMS["d"])
    peak = 12
    state = {"start": locator.params.spec.min_copy}

    def sharp(feat):
      n = feat.size(-2)
      vals = feat.new_full((n,), -20.0)
      offs = torch.arange(state["start"], state["start"] + n)
      vals[offs == peak] = 20.0
      state["start"] += n
      return vals.reshape(*feat.shape[:-1], 1)

    with patch.object(locator.stop_head, "forward", side_effect=sharp):
      self.assertEqual(locator.locate(x, 0, q), peak)
    self.assertLess(state["start"], len(x))

  def test_train_loss_and_training_loops(self):
    torch.manual_seed(11)
    locator = make_r()
    tokens = [i % 7 for i in range(120)]
    labels = [(120, 4, 80), (90, 30, 90)]
    hidden = hidden_states(len(tokens))
    x = locator.encode_src(hidden)
    idx = [t - 1 for t, _, _ in labels]
    q = locator.encode_query([h[idx] for h in hidden])
    losses = locator.loss(x, labels, q)
    self.assertCountEqual(losses, ["end"])
    self.assertTrue(losses["end"].isfinite())
    losses["end"].backward()
    modules = {
      "encoder": locator.src_encoder.projs, "query": locator.query_encoder,
      "gdn": locator.gdn, "stop": locator.stop_head,
    }
    for name, module in modules.items():
      grads = [p.grad for p in module.parameters()]
      self.assertTrue(all(g is not None for g in grads), name)
      total = sum(g.abs().sum().item() for g in grads)
      self.assertGreater(total, 0., name)
      for grad in grads:
        self.assertTrue(grad.isfinite().all(), name)
    x = locator.encode_src(hidden)
    q = locator.encode_query([h[idx] for h in hidden])
    totals = train_r.backward_r(locator, x, labels, len(labels), 1, q=q)
    self.assertEqual(list(totals), ["end"])
    self.assertGreater(float(totals["end"]), 0.)
    self.assertGreater(
      locator.query_encoder.projs[0].weight.grad.abs().sum(), 0.,
    )

    def source(ids=None):
      return hidden

    with patch(
      "train.r_locator.train.build_labels",
      return_value=(tokens, labels),
    ):
      counts = train_r.eval_r(locator, [({}, source)], 32)["data"]
    self.assertEqual(counts["labels"], len(labels))
    self.assertEqual(counts["positive"], len(labels))
    self.assertGreater(counts["loss"], 0.)

  def test_block_streaming_matches_full(self):
    torch.manual_seed(3)
    block = GDN(DIMS["d"], 4).eval()
    states = torch.randn(12, DIMS["d"])
    with torch.no_grad():
      full, conv, recur = block.forward_seq(states, None, None)
      outs, conv_state, recur_state = [], None, None
      for start in range(0, len(states), 4):
        out, conv_state, recur_state = block.forward_seq(
          states[start : start + 4], conv_state, recur_state,
        )
        outs.append(out)
      streamed = torch.cat(outs)
    torch.testing.assert_close(streamed, full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(conv_state, conv)
    torch.testing.assert_close(recur_state, recur, atol=1e-4, rtol=1e-4)

class BackendRegistryTest(unittest.TestCase):
  def test_defaults_and_registry(self):
    self.assertEqual(L_BACKENDS, {"attn": AttnLLocator})
    self.assertEqual(DEFAULT_L_BACKEND, "attn")
    self.assertIsInstance(make_l(), L_BACKENDS[DEFAULT_L_BACKEND])
    with self.assertRaises(AssertionError):
      build_l_locator("missing")

class TinyRLocator(nn.Module):
  def __init__(self, d_model=32, d=16, min_copy=MIN_COPY):
    super().__init__()
    self.params = Params(
      model=Model(hidden_size=d_model), spec=Spec(min_copy=min_copy),
    )
    self.src_encoder = FeatureEncoder(self.params, d)
    self.query_encoder = FeatureEncoder(self.params, d)
    self.head = nn.Linear(d, 1)

  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def prepare_eval(self, x):
    return self.head(x).squeeze(-1)

  def locate(self, x, l, q):
    assert q is not None
    return min(l + self.params.spec.min_copy, len(x))

  def loss(self, x, labels, q):
    assert q is not None
    b = Labels(x, labels)
    scores = self.prepare_eval(x)
    picked = scores.gather(0, (b.r - 1).clamp_min(0))
    target = (b.r - b.l).to(picked.dtype)
    return {"custom": F.smooth_l1_loss(picked, target)}

class DecoupledRBackendTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)
    self.locator = TinyRLocator()
    length = 64
    self.tokens = list(range(1, length + 1))
    self.labels = [(length - 1, 0, 32), (length - 2, 4, 20)]
    self.hidden = tuple(
      torch.randn(length - 1, DIMS["d_model"]) for _ in HIDDEN_LAYERS
    )

  def test_eval_r_without_end_head(self):
    self.assertFalse(hasattr(self.locator, "end_head"))
    hidden = self.hidden

    def source(ids=None):
      return hidden

    with patch(
      "train.r_locator.train.build_labels",
      return_value=(self.tokens, self.labels),
    ):
      counts = train_r.eval_r(self.locator, [({}, source)], 32)["data"]
    self.assertEqual(counts["labels"], len(self.labels))
    self.assertEqual(counts["positive"], len(self.labels))
    self.assertGreater(counts["loss"], 0.)

  def test_backward_r_uses_backend_loss(self):
    x = self.locator.encode_src(self.hidden)
    idx = [t - 1 for t, _, _ in self.labels]
    q = self.locator.encode_query([h[idx] for h in self.hidden])
    totals = train_r.backward_r(
      self.locator, x, self.labels, len(self.labels), 1, q,
    )
    self.assertEqual(list(totals), ["custom"])
    self.assertTrue(totals["custom"].isfinite())
    grad = self.locator.head.weight.grad
    self.assertIsNotNone(grad)
    self.assertGreater(grad.abs().sum().item(), 0.)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
