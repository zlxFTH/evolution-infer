import sys
from tempfile import TemporaryDirectory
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
from evo_infer.l_locator import LLocator, LSession, commit_l_batch
from evo_infer.params import (
  LLocator as LParams, Model, Params, RLocator as RParams, Spec,
)
from evo_infer.r_locator import RLocator, RSession, commit_r_batch
from evo_infer.utils.encoder import FeatureEncoder
from evo_infer.utils.gdn import GDN
from evo_infer.utils.index import build_candidates
from scripts.train_r_locator import eval_split
from train.r_locator import train as train_r
from train.utils.features import prefetch_items

HIDDEN_LAYERS = Spec().hidden_layers
MIN_COPY = Spec().min_copy

DIMS = {"d_model": 32, "d": 16}
PATTERN = list(range(1, MIN_COPY + 1))

def make_l(**overrides):
  d_model = overrides.pop("d_model", 32)
  d = overrides.pop("d", 16)
  min_copy = overrides.pop("min_copy", MIN_COPY)
  params = Params(
    model=Model(hidden_size=d_model),
    spec=Spec(locator_dim=d, min_copy=min_copy),
    l_locator=LParams(**overrides),
  )
  return LLocator(params)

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

  def test_project_kv_rotates_by_position(self):
    locator = make_l()
    cfg = locator.params.l_locator
    x = torch.randn(7, DIMS["d"])
    shape = (7, cfg.num_heads, DIMS["d"] // cfg.num_heads)
    k, v = locator.project_kv(x, 3)
    self.assertEqual(k.shape, shape)
    self.assertEqual(v.shape, shape)
    k0, v0 = locator.project_kv(x, 0)
    self.assertFalse(torch.allclose(k, k0))
    torch.testing.assert_close(v, v0)

  def test_causal_prefix_invariance(self):
    locator = make_l().eval()
    prompt = PATTERN * 4
    tokens = prompt + PATTERN + [9, 8, 7]
    t = len(prompt)
    labels = [(t, len(tokens), 1)]
    cands = build_candidates(
      tokens, len(prompt), labels, MIN_COPY,
      locator.params.l_locator.right_window,
    )
    x = torch.randn(len(tokens), DIMS["d"], requires_grad=True)
    q = torch.randn(1, DIMS["d"])
    loss = sum(locator.loss(x, labels, q, cands).values())
    prefix = sum(locator.loss(x[:t], labels, q, cands).values())
    torch.testing.assert_close(prefix, loss)
    loss.backward()
    self.assertEqual(x.grad[t:].abs().sum().item(), 0.)
    self.assertGreater(x.grad[:t].abs().sum().item(), 0.)

  def test_locate_and_locate_topk(self):
    locator = make_l(start_threshold=0.5).eval()
    x = torch.randn(16, DIMS["d"])
    k, v = locator.project_kv(x, 0)
    q = torch.randn(1, DIMS["d"])
    cands = [(0, 0), (2, 1), (5, 0), (8, 2)]
    self.assertEqual(locator.locate(k, v, [], q, 1), [])
    self.assertEqual(locator.locate(k, v, [], q, 4), [])

    fixed = torch.tensor([-1.0, 2.5, 0.8, 1.5])
    with patch.object(
      locator, "forward_scores", return_value=fixed,
    ):
      top1 = locator.locate(k, v, cands, q, 1)
      self.assertEqual(top1[0][0], 2)
      top = locator.locate(k, v, cands, q, 2)
      self.assertAlmostEqual(top[0][1], 2.5)
      self.assertEqual([pos for pos, _ in top], [2, 8])
      # Once triggered (max > thresh), top_k > 1 returns unfiltered Top-k.
      top4 = locator.locate(k, v, cands, q, 4)
      self.assertEqual([pos for pos, _ in top4], [2, 8, 5, 0])
      locator.params.l_locator.start_threshold = 0.99
      self.assertEqual(locator.locate(k, v, cands, q, 4), [])
      self.assertEqual(locator.locate(k, v, cands, q, 1), [])

  def test_session_commit_and_locate(self):
    locator = make_l().eval()
    prompt = PATTERN * 3
    extra = PATTERN + [9]
    tokens = prompt + extra
    hidden = hidden_states(len(tokens))
    session = LSession(locator, prompt, len(extra) + 1)
    for end in (len(prompt), len(tokens)):
      start = session.t
      session.commit(tokens[start:end], [h[start:end] for h in hidden])
    self.assertEqual(session.t, len(tokens))
    x = locator.encode_src(hidden)
    k, v = locator.project_kv(x, 0)
    q = locator.encode_query([h[-1:] for h in hidden])
    torch.testing.assert_close(session.k[:len(tokens)], k)
    torch.testing.assert_close(session.v[:len(tokens)], v)
    torch.testing.assert_close(session.last_q, q)
    cands = session.index.candidates(tokens[-2])
    self.assertTrue(cands)
    expected = locator.locate(k, v, cands, q, 1)
    self.assertEqual(session.locate(tokens[-2], 1), expected)
    self.assertEqual(session.locate(99, 1), [])

  def test_batch_commit_and_locate_match_single(self):
    l_loc = make_l(start_threshold=0.01).eval()
    r_loc = make_r().eval()
    prompts = [PATTERN * 2 + [8], PATTERN * 3, PATTERN + [7, 8]]
    extras = [[1, 2], [1, 2, 3], [9]]
    h_p = [hidden_states(len(p)) for p in prompts]
    h_e = [hidden_states(len(e)) for e in extras]

    ls_ref, rs_ref = [], []
    ls_bat, rs_bat = [], []
    for p, e, hp, he in zip(prompts, extras, h_p, h_e):
      ls_ref.append(LSession(l_loc, p, len(e) + 1))
      rs_ref.append(RSession(r_loc, p, len(e) + 1))
      ls_bat.append(LSession(l_loc, p, len(e) + 1))
      rs_bat.append(RSession(r_loc, p, len(e) + 1))
      ls_ref[-1].commit(p, hp)
      ls_ref[-1].commit(e, he)
      rs_ref[-1].commit(hp)
      rs_ref[-1].commit(he)

    for ids_list, hs in ((prompts, h_p), (extras, h_e)):
      packed = tuple(
        torch.cat([h[i] for h in hs], dim=0) for i in range(len(HIDDEN_LAYERS))
      )
      spans, last_idx, off = [], [], 0
      for ids in ids_list:
        spans.append((off, off + len(ids)))
        last_idx.append(off + len(ids) - 1)
        off += len(ids)
      commit_l_batch(l_loc, ls_bat, ids_list, packed, spans, last_idx)
      commit_r_batch(r_loc, rs_bat, packed, spans, last_idx)

    for a, b in zip(ls_ref, ls_bat):
      self.assertEqual(a.t, b.t)
      torch.testing.assert_close(a.k[: a.t], b.k[: b.t])
      torch.testing.assert_close(a.v[: a.t], b.v[: b.t])
      torch.testing.assert_close(a.last_q, b.last_q)
    for a, b in zip(rs_ref, rs_bat):
      self.assertEqual(a.t, b.t)
      torch.testing.assert_close(a.x[: a.t], b.x[: b.t])
      torch.testing.assert_close(a.last_q, b.last_q)

    next_ids = [1, 99, 2]
    for top_k in (1, 2):
      got = l_loc.locate_batch(ls_bat, next_ids, top_k)
      exp = [s.locate(nid, top_k) for s, nid in zip(ls_ref, next_ids)]
      self.assertEqual(len(got), len(exp))
      for g_row, e_row in zip(got, exp):
        self.assertEqual([p for p, _ in g_row], [p for p, _ in e_row])
        for (_, gs), (_, es) in zip(g_row, e_row):
          self.assertAlmostEqual(gs, es, places=5)

  def test_loss_backward_reaches_all_params(self):
    locator = make_l()
    prompt = PATTERN * 3 + [1, 9, 9, 9, 9]
    tokens = prompt + PATTERN + [9]
    t = len(prompt)
    labels = [(t, len(tokens), 1), (t + 1, len(tokens), 0)]
    cands = build_candidates(
      tokens, len(prompt), labels, MIN_COPY,
      locator.params.l_locator.right_window,
    )
    hidden = hidden_states(len(tokens) - 1)
    x = locator.encode_src(hidden)
    idx = [y[0] - 1 for y in labels]
    q = locator.encode_query([h[idx] for h in hidden])
    losses = locator.loss(x, labels, q, cands)
    self.assertCountEqual(losses, ("pos", "neg", "rank"))
    for loss in losses.values():
      self.assertTrue(loss.isfinite())
      self.assertGreater(loss.item(), 0.)
    sum(losses.values()).backward()
    for name, param in locator.named_parameters():
      self.assertIsNotNone(param.grad, name)
      self.assertTrue(param.grad.isfinite().all(), name)
      self.assertGreater(param.grad.abs().sum().item(), 0., name)

  def test_loss_matches_zlpr_and_plackett_luce(self):
    locator = make_l().eval()
    x = torch.randn(32, DIMS["d"])
    q = torch.randn(3, DIMS["d"])
    labels = [(25, 32, 1), (26, 32, 0), (27, 32, 1)]
    cands = [
      ([0], [0], [10]),
      ([1], [0], [2]),
      ([2, 3, 4, 5, 6], [0, 0, 0, 0, 0], [20, 12, 7, 2, 1]),
    ]
    s = torch.tensor([1.2, -0.4, 2.0, 0.8, 0.3, -0.5, -1.1])
    with patch.object(locator, "forward_scores", return_value=s):
      out = locator.loss(x, labels, q, cands)

    s_one_pos = s[0:1]
    s_one_neg = s[1:2]
    s_multi   = s[2:]
    exp_pos = (
      F.binary_cross_entropy_with_logits(s_one_pos, torch.ones_like(s_one_pos))
      + F.softplus(-torch.logsumexp(s_multi[0:1], dim=0))
    )
    exp_neg = (
      F.binary_cross_entropy_with_logits(s_one_neg, torch.zeros_like(s_one_neg))
      + F.softplus(torch.logsumexp(s_multi[3:], dim=0))
    )
    exp_rank = (
      (torch.logsumexp(s_multi, dim=0) - s_multi[0])
      + (torch.logsumexp(s_multi[1:], dim=0) - s_multi[1])
      + (torch.logsumexp(s_multi[2:], dim=0) - s_multi[2])
    )
    torch.testing.assert_close(out["pos"], exp_pos)
    torch.testing.assert_close(out["neg"], exp_neg)
    torch.testing.assert_close(out["rank"], exp_rank)

    # Perturbing suboptimal valid score (m=12) must not affect pos/neg gate.
    s_alt = s.clone()
    s_alt[3] = 5.0
    with patch.object(locator, "forward_scores", return_value=s_alt):
      alt = locator.loss(x, labels, q, cands)
    torch.testing.assert_close(alt["pos"], out["pos"])
    torch.testing.assert_close(alt["neg"], out["neg"])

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
    session = RSession(locator, prompt, len(tokens) - len(prompt))
    self.assertIsInstance(session, RSession)
    session.commit(hidden)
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
    loss = locator.loss(x, labels, q)
    prefix = locator.loss(x[:90], labels, q)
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

    with patch.object(
      locator.stop_head, "forward", side_effect=sharp,
    ):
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
    loss = locator.loss(x, labels, q)
    self.assertTrue(loss.isfinite())
    loss.backward()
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

    def source(ids):
      return hidden

    with patch(
      "scripts.train_r_locator.r_labels",
      return_value=(tokens, labels),
    ):
      items = [({"_domain": "code"}, source)]
      counts = eval_split(locator, items, 0.05)["by_domain"]["Overall"]
    self.assertEqual(counts["n"], len(labels))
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
    l = x.new_tensor([start for _, start, _ in labels], dtype=torch.long)
    r = x.new_tensor([end for _, _, end in labels], dtype=torch.long)
    scores = self.prepare_eval(x)
    picked = scores.gather(0, (r - 1).clamp_min(0))
    target = (r - l).to(picked.dtype)
    return F.smooth_l1_loss(picked, target)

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
    with patch(
      "scripts.train_r_locator.r_labels",
      return_value=(self.tokens, self.labels),
    ):
      items = [({"_domain": "code"}, self.hidden)]
      counts = eval_split(self.locator, items, 0.05)["by_domain"]["Overall"]
    self.assertEqual(counts["n"], len(self.labels))
    self.assertGreater(counts["loss"], 0.)

  def test_backward_r_uses_backend_loss(self):
    x = self.locator.encode_src(self.hidden)
    idx = [t - 1 for t, _, _ in self.labels]
    q = self.locator.encode_query([h[idx] for h in self.hidden])
    totals = train_r.backward_r(
      self.locator, x, self.labels, len(self.labels), 1, q,
    )
    self.assertEqual(list(totals), ["end"])
    self.assertTrue(totals["end"].isfinite())
    grad = self.locator.head.weight.grad
    self.assertIsNotNone(grad)
    self.assertGreater(grad.abs().sum().item(), 0.)

class PrefetchItemsTest(unittest.TestCase):
  def test_order_and_source_types(self):
    with TemporaryDirectory() as tmp:
      root  = Path(tmp)
      items = []
      n = 10
      for i in range(n):
        path = root / f"{i}.pt"
        torch.save((torch.full((2, 4), float(i)),), path)
        items.append((i, path))
      mem = (torch.full((2, 4), 99.0),)
      fn  = lambda ids: mem
      items.append((n, mem))
      items.append((n + 1, fn))

      out = list(prefetch_items(items))
      self.assertEqual([k for k, _ in out], list(range(n + 2)))
      for i in range(n):
        self.assertTrue(torch.equal(out[i][1][0], torch.full((2, 4), float(i))))
      self.assertIs(out[n][1], mem)
      self.assertIs(out[n + 1][1], fn)

  def test_early_break_closes_cleanly(self):
    with TemporaryDirectory() as tmp:
      root  = Path(tmp)
      items = []
      for i in range(6):
        path = root / f"{i}.pt"
        torch.save((torch.tensor([i]),), path)
        items.append((i, path))
      seen = []
      for row, val in prefetch_items(items):
        seen.append((row, int(val[0].item())))
        if len(seen) == 2:
          break
      self.assertEqual(seen, [(0, 0), (1, 1)])

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
