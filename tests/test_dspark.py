import math
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer import dspark
from evo_infer.cache.batch import Batch
from evo_infer.cache.cache import PagedCache
from evo_infer.engine.engine import LLMEngine
from evo_infer.engine.sampling import verify_draft
from evo_infer.mix import MixDraft
from evo_infer.model.qwen import Qwen
from evo_infer.params import (
  Cache, DSpark, Model, Params, Runtime, Scheduler, Spec,
)
from scripts.dataset.dp import mark_interval
from train.dspark.data import (
  branch_prefix_spans, strided_anchors, training_example,
)
from train.dspark.forward import FrozenHeads, blocks_hidden, score_blocks
from train.dspark.loss import (
  DSPARK_LOSS_DECAY_GAMMA, fenbu_loss, mode_a_loss,
)
from train.dspark.train import backward_dual_loss, fit_sts_temperatures
from train.utils.common import prefill_hidden

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, num_linear_kernel=4,
    num_linear_kq_heads=2, num_linear_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_layers=4, selected_hidden_layers=(0, 1, 2, 3),
  )

def draft_params():
  return Params(
    runtime=Runtime(device="cpu"),
    model=model_cfg(),
    dspark=DSpark(
      normal_size=4, mix_size=16, num_layers=2, num_heads=4,
      num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
    ),
  )

class SchedulerTest(unittest.TestCase):
  def test_hardware_aware_prefix_scheduling(self):
    probs = torch.tensor([[0.9, 0.8, 0.1], [0.8, 0.8, 0.9], [1.0, 1.0, 1.0]])
    mk = lambda c, r: dspark.Scheduler(
      Params(spec=Spec(verify_cost=c, undo_cost=r)),
    )
    scheduler = mk(0.03, 0.0)
    self.assertEqual(scheduler.schedule(probs, [3, 3, 1]), [2, 3, 1])
    self.assertEqual(mk(0.27, 0.0).schedule(probs, [3, 3, 1]), [1, 0, 1])
    self.assertEqual(mk(0.5, 0.0).schedule(probs, [3, 3, 1]), [0, 0, 0])
    self.assertEqual(scheduler.schedule(probs, [0, 0, 0]), [0, 0, 0])
    # High undo_cost prunes uncertain steps; lightweight replay unlocks them.
    risky = torch.tensor([[0.99, 0.99, 0.4]])
    self.assertEqual(mk(0.05, 1.0).schedule(risky, [3]), [2])
    self.assertEqual(mk(0.003, 0.01).schedule(risky, [3]), [3])

class VerifyTest(unittest.TestCase):
  def test_greedy_prefix_and_bonus(self):
    logits = torch.eye(3)
    self.assertEqual(verify_draft(logits, [0, 1], None, 0.0), ([0, 1, 2], 2))
    self.assertEqual(verify_draft(logits, [0, 2], None, 0.0), ([0, 1], 1))
    self.assertEqual(verify_draft(logits, [1, 2], None, 0.0), ([0], 0))
    self.assertEqual(verify_draft(logits, [], None, 0.0), ([0], 0))

class EngineTest(unittest.TestCase):
  prompts = [[1, 2, 3, 4, 5], [6, 3], [8, 7, 5, 3]]

  def setUp(self):
    torch.manual_seed(23)
    self.model_cfg = model_cfg()
    self.model = Qwen(self.params()).eval()
    self.drafter = dspark.Model(draft_params()).eval()

  def params(self, **overrides):
    values = dict(
      max_seqs=3, max_batched_tokens=16, block_size=4,
    ) | overrides
    return Params(
      runtime=Runtime(
        device="cpu", dtype=values.get("dtype", torch.bfloat16),
      ),
      scheduler=Scheduler(
        max_seqs=values["max_seqs"],
        max_batched_tokens=values["max_batched_tokens"],
      ),
      cache=Cache(block_size=values["block_size"]),
      model=values.get("model", self.model_cfg),
    )

  def limits(self, **overrides):
    blocks = overrides.get("num_kvcache_blocks", 16)
    return patch(
      "evo_infer.engine.engine.auto_num_blocks", return_value=blocks,
    )

  def base(self, **overrides):
    with self.limits(**overrides):
      return LLMEngine(self.model, params=self.params(**overrides))

  def engine(self, **overrides):
    params = self.params(**overrides)
    params.spec.mode = "dspark"
    with (
      self.limits(**overrides),
      patch(
        "evo_infer.dspark.Model", return_value=self.drafter,
      ),
    ):
      return LLMEngine(self.model, params=params)

  def assert_released(self, engine, num_blocks=16, num_seqs=3):
    self.assertTrue(engine.scheduler.is_finished())
    blocks = engine.block_manager
    self.assertCountEqual(blocks.free_block_ids, range(num_blocks))
    self.assertCountEqual(blocks.free_gdn_ids, range(num_seqs))

  @torch.inference_mode()
  def test_packed_hidden_and_logits(self):
    cfg = replace(self.model_cfg, selected_hidden_layers=(3, 0))
    params = self.params(dtype=torch.float32, model=cfg)
    model = Qwen(params).eval()
    with self.limits():
      engine = LLMEngine(model, params=params)
    for prompt in self.prompts:
      engine.add_request(prompt, engine.params.runtime.max_gen_tokens)
    seqs, is_prefill = engine.scheduler.schedule()

    def forward(last_only):
      for seq in seqs:
        engine.cache.reset_gdn(seq.gdn_id)
      batch = Batch.from_seqs(seqs, params, is_prefill, need_selected=True)
      return model(batch, engine.cache, last_only)

    full, hidden, selected = forward(False)
    last, hidden_last, hiddens = forward(True)
    packed_len = sum(map(len, self.prompts))
    self.assertEqual(full.shape, (packed_len, self.model_cfg.vocab_size))
    self.assertEqual(hidden.shape, (packed_len, self.model_cfg.hidden_size))
    self.assertEqual(len(selected), 2)
    # Layer 3 is requested first, before layer 0.
    torch.testing.assert_close(model.model.norm(selected[0]), hidden)
    torch.testing.assert_close(last, full[[4, 6, 10]])
    torch.testing.assert_close(hidden_last, hidden, rtol=0, atol=0)
    torch.testing.assert_close(selected, hiddens, rtol=0, atol=0)
    start = 0
    for prompt in self.prompts:
      n = len(prompt)
      batch = Batch.single(torch.tensor(prompt), params)
      cache = PagedCache(len(batch.block_tables[0]), params)
      cache.reset_gdn(0)
      _, _, single = model(batch, cache, last_only=False)
      packed = tuple(h[start:start + n] for h in selected)
      torch.testing.assert_close(packed, single)
      start += n

  def test_full_accept_partial_replay_and_confidence_truncation(self):
    engine = self.engine()
    expected = self.base().generate(self.prompts, 8)
    seqs = [
      engine.add_request(prompt, 8) for prompt in self.prompts
    ]
    engine.step()
    drafts = [output[1:5] for output in expected]
    drafts[1][1] = (drafts[1][1] + 1) % self.model_cfg.vocab_size
    confidence = torch.tensor([[1, 1, 0.01, 1], [1, 1, 1, 1], [0.01, 1, 1, 1]])
    with (
      patch.object(
        self.drafter, "draft", return_value=(drafts, confidence, None),
      ),
      patch.object(self.model, "forward", wraps=self.model.forward) as forward,
      patch.object(
        self.model.model, "forward", wraps=self.model.model.forward,
      ) as backbone,
      patch.object(
        engine.cache, "restore_gdn", wraps=engine.cache.restore_gdn,
      ) as restore,
      patch.object(
        engine, "_replay_gdn", wraps=engine._replay_gdn,
      ) as replay_gdn,
      patch.object(
        engine.scheduler, "postprocess", wraps=engine.scheduler.postprocess,
      ) as post,
    ):
      self.assertEqual(engine.step(), [])
    post.assert_called_once_with(
      seqs, [expected[0][1:4], expected[1][1:3], expected[2][1:2]], False,
    )
    self.assertEqual([
      (c.args[0].q_lens, c.args[2])
      for c in forward.call_args_list
    ], [([3, 5, 1], False)])
    # GDN-only replay skips full-backbone re-forward completely.
    self.assertEqual(
      [c.args[0].q_lens for c in backbone.call_args_list],
      [[3, 5, 1]],
    )
    restore.assert_called_once()
    self.assertEqual(restore.call_args.args[0], [seqs[1].gdn_id])
    replay_gdn.assert_called_once()
    self.assertEqual(
      [e - s for s, e in replay_gdn.call_args.args[1]], [2],
    )
    self.assertEqual([s.num_gen_tokens for s in seqs], [4, 3, 2])
    for seq in seqs:
      self.assertEqual(seq.num_cached_tokens, seq.num_tokens - 1)
      self.assertEqual(len(seq.block_table), (seq.num_cached_tokens + 3) // 4)
    while not engine.scheduler.is_finished():
      engine.step()
    self.assertEqual([s.gen_token_ids for s in seqs], expected)
    self.assert_released(engine)

  def test_eos_inside_an_accepted_prefix(self):
    count = 8
    full = self.base().generate(self.prompts, max_gen_tokens=count)
    output = full[0]
    eos = next(token for token in output[1:4] if token != output[0])
    cfg = replace(self.model_cfg, eos_token_id=eos)
    engine = self.engine(model=cfg)
    expected = self.base(model=cfg).generate(
      self.prompts, max_gen_tokens=count,
    )
    seqs = [
      engine.add_request(p, max_gen_tokens=count) for p in self.prompts
    ]
    engine.step()
    self.assertIn(seqs[0], engine.scheduler.running)
    outputs = dict(zip(seqs, full))
    drafts = [outputs[seq][1:5] for seq in engine.scheduler.running]
    n = len(drafts)
    result = drafts, torch.ones(n, self.drafter.params.dspark.normal_size), None
    with patch.object(self.drafter, "draft", return_value=result):
      self.assertIn(seqs[0], engine.step())
    self.assertEqual(
      seqs[0].gen_token_ids, output[:output.index(eos) + 1],
    )
    while not engine.scheduler.is_finished():
      engine.step()
    self.assertEqual([s.gen_token_ids for s in seqs], expected)
    self.assert_released(engine)

  def test_kv_pressure_chunked_prefill_and_preemption(self):
    overrides = dict(num_kvcache_blocks=4, max_batched_tokens=4)
    prompts = self.prompts[:2]
    count = 7
    expected = self.base(**overrides).generate(
      prompts, max_gen_tokens=count,
    )
    engine = self.engine(**overrides)
    scheduler = engine.scheduler
    with patch.object(scheduler, "preempt", wraps=scheduler.preempt) as evict:
      actual = engine.generate(prompts, max_gen_tokens=count)
    evict.assert_called()
    self.assertEqual(actual, expected)
    self.assert_released(engine, num_blocks=4)

  def test_engine_builds_drafter_before_auto_num_blocks(self):
    order = []
    params = self.params()
    params.spec.mode = "dspark"

    def fake_build(model, p):
      order.append("drafter")
      return None

    def fake_auto(p, block_bytes, reserve_bytes):
      self.assertEqual((block_bytes, reserve_bytes), (0, 0))
      order.append("auto_num_blocks")
      return 16

    with (
      patch("evo_infer.engine.engine.build_drafter", side_effect=fake_build),
      patch("evo_infer.engine.engine.auto_num_blocks", side_effect=fake_auto),
    ):
      LLMEngine(self.model, params=params)
    self.assertEqual(order, ["drafter", "auto_num_blocks"])

def _commit_kv(drafter, hiddens):
  n      = len(hiddens[0])
  bs     = drafter.params.cache.block_size
  pages  = max(1, (n + bs - 1) // bs)
  cache  = dspark.KVCache(pages, drafter)
  pos    = torch.arange(n, dtype=torch.long, device=hiddens[0].device)
  dspark.commit(drafter, cache, hiddens, pos, pos)
  return cache, list(range(pages)), n

def _forward_train(
  drafter, prefix_hiddens, starts, start_tokens, target_tokens,
  embed_tokens, lm_head,
):
  ctx_pos = torch.arange(len(prefix_hiddens[0]), device=starts.device)
  ctx_kvs = drafter.encode(prefix_hiddens, ctx_pos)
  h       = blocks_hidden(drafter, ctx_kvs, starts, start_tokens, embed_tokens)
  return score_blocks(
    drafter, h, start_tokens, target_tokens, embed_tokens, lm_head(h),
  )

class ModelTest(unittest.TestCase):
  @torch.inference_mode()
  def test_greedy_drafts_match_forward_train(self):
    torch.manual_seed(18)
    params = draft_params()
    m, d = params.model, params.dspark
    drafter = dspark.Model(params).eval()
    embed_tokens = torch.nn.Embedding(m.vocab_size, m.hidden_size)
    lm_head = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
    t_len = 7
    prefix = tuple(
      torch.randn(t_len, m.hidden_size) for _ in m.selected_hidden_layers
    )
    starts = torch.tensor([3, 5])
    start_toks = torch.tensor([1, 2])
    cache, btable, _ = _commit_kv(drafter, prefix)
    tokens, confidence, probs = drafter.draft(
      cache, [btable, btable], [3, 5], [1, 2],
      embed_tokens, lm_head, 0.0,
    )
    self.assertIsNone(probs)
    logits, expected_conf = _forward_train(
      drafter, prefix, starts, start_toks, torch.tensor(tokens),
      embed_tokens, lm_head,
    )
    self.assertEqual(logits.shape, (2, d.normal_size, m.vocab_size))
    self.assertEqual(confidence.shape, (2, d.normal_size))
    torch.testing.assert_close(
      confidence, expected_conf, rtol=1e-4, atol=1e-4,
    )
    self.assertEqual(tokens, logits.argmax(dim=-1).tolist())

  @torch.inference_mode()
  def test_forward_train_has_no_future_leakage(self):
    torch.manual_seed(7)
    params = draft_params()
    m = params.model
    drafter = dspark.Model(params).eval()
    embed_tokens = torch.nn.Embedding(m.vocab_size, m.hidden_size)
    lm_head = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
    prefix = tuple(
      torch.randn(8, m.hidden_size) for _ in m.selected_hidden_layers
    )
    perturbed = tuple(h.clone() for h in prefix)
    for h in perturbed:
      h[4:].add_(10.0)
    anchors = torch.tensor([4, 6])
    toks = torch.tensor([1, 2])
    tgt = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
    l1, c1 = _forward_train(
      drafter, prefix, anchors, toks, tgt, embed_tokens, lm_head,
    )
    l2, c2 = _forward_train(
      drafter, perturbed, anchors, toks, tgt, embed_tokens, lm_head,
    )
    torch.testing.assert_close(l1[0], l2[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(c1[0], c2[0], rtol=1e-5, atol=1e-5)

  @torch.inference_mode()
  def test_verify_prefix_is_causal(self):
    torch.manual_seed(31)
    params = draft_params()
    m = params.model
    drafter = MixDraft(params).eval()
    embed_tokens = torch.nn.Embedding(m.vocab_size, m.hidden_size)
    lm_head = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
    ctx_len = 6
    prefix = tuple(
      torch.randn(ctx_len, m.hidden_size) for _ in m.selected_hidden_layers
    )
    cache, btable, t = _commit_kv(drafter, prefix)

    pref_t = torch.tensor([1, 3, 4, 5, 6, 7], dtype=torch.long)
    p_lin = drafter.verify_prefix(
      cache, btable, t, pref_t, embed_tokens, lm_head,
    )
    # Perturbing token at step 3 must not alter verify_prefix for steps 0..2.
    alt_t = pref_t.clone()
    alt_t[4] = (alt_t[4] + 1) % m.vocab_size
    p_alt = drafter.verify_prefix(
      cache, btable, t, alt_t, embed_tokens, lm_head,
    )
    torch.testing.assert_close(p_lin[:3], p_alt[:3], rtol=1e-5, atol=1e-5)

  def test_fit_sts_temperatures_reduces_calibration_error(self):
    torch.manual_seed(9)
    logits = torch.full((64, 4), 3.0)
    accepts = (torch.rand(64, 4) < 0.6).float()
    surv = accepts.cumprod(dim=1)
    before = torch.nn.functional.binary_cross_entropy(
      logits.sigmoid().cumprod(dim=1), surv,
    )
    temps = fit_sts_temperatures(logits, accepts)
    after = torch.nn.functional.binary_cross_entropy(
      (logits / temps).sigmoid().cumprod(dim=1).clamp(1e-6, 1 - 1e-6), surv,
    )
    self.assertTrue((temps > 1.0).all().item())
    self.assertLess(after.item(), before.item())

class TrainTest(unittest.TestCase):
  def _target(self):
    target = Qwen(Params(
      runtime=Runtime(device="cpu", dtype=torch.float32), model=model_cfg(),
    )).eval()
    target.requires_grad_(False)
    heads = FrozenHeads(
      target.model.embed_tokens, target.model.norm, target.lm_head,
    )
    return target, heads

  def test_distillation_gradients_reach_all_draft_parameters(self):
    torch.manual_seed(12)
    target, heads = self._target()
    drafter = MixDraft(draft_params())
    row = {
      "prompt_ids": [1, 2, 10, 11, 12, 13, 14, 20, 10, 11, 12, 13, 14, 21],
      "cot_ids":    [3, 4],
      "output_ids": [10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26],
    }
    mark_interval([row])
    tokens, anchors, segs = training_example(row, drafter.normal_size)
    with torch.no_grad():
      _, selected = prefill_hidden(target, torch.tensor(tokens[:-1]))
    item = {
      "tokens": tokens, "anchors": anchors, "copy_segs": segs,
      "selected": selected,
    }
    result = backward_dual_loss(
      drafter, heads, [item], random.Random(43), stride=1, offset=0,
      chunk_anchors=2, chunk_prefix_tokens=8,
    )
    self.assertGreater(result["num_branches"], 0)
    self.assertTrue(math.isfinite(result["total"]))
    for name, param in drafter.named_parameters():
      with self.subTest(param=name):
        self.assertTrue(param.grad.isfinite().all().item())
        self.assertGreater(param.grad.abs().sum().item(), 0)
    self.assertTrue(all(p.grad is None for p in target.parameters()))

  def test_weighted_loss_and_detached_confidence_label(self):
    logits = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], requires_grad=True)
    conf = torch.full((1, 2), 0.8, requires_grad=True)
    teacher = torch.zeros_like(logits, requires_grad=True)
    baseline = mode_a_loss(logits, teacher, conf)
    grad, conf_grad, teacher_grad = torch.autograd.grad(
      baseline, (logits, conf, teacher), allow_unused=True,
    )
    self.assertTrue(conf_grad.isfinite().all().item())
    self.assertTrue((conf_grad != 0).all().item())
    self.assertIsNone(teacher_grad)
    ce, tv = fenbu_loss(logits, teacher)
    w = (-torch.arange(2).float() / DSPARK_LOSS_DECAY_GAMMA).exp()
    distill = ((ce + tv) * (w / w.sum())).sum(1).mean()
    expected, = torch.autograd.grad(distill, (logits,))
    torch.testing.assert_close(grad, expected, atol=0, rtol=0)
    decay = torch.tensor(-1 / DSPARK_LOSS_DECAY_GAMMA).exp()
    torch.testing.assert_close(grad[:, 1], grad[:, 0] * decay)

  def test_strided_anchors_and_chunked_backward_exact(self):
    pool = list(range(10, 27))
    covered = [a for off in range(4) for a in strided_anchors(pool, 4, off)]
    self.assertEqual(sorted(covered), pool)
    self.assertEqual(strided_anchors([5, 6], 4, 3), [5])

    torch.manual_seed(21)
    params = draft_params()
    target, heads = self._target()
    row = {
      "prompt_ids": [
        1, 2,
        10, 11, 12, 13, 14, 30,
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 31,
      ],
      "cot_ids": [3, 4],
      "output_ids": [
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 32,
        10, 11, 12, 13, 14, 15, 16, 33, 34, 35,
      ],
    }
    mark_interval([row])
    tokens, anchors, copy_segs = training_example(
      row, params.dspark.normal_size,
    )
    min_c = params.spec.min_copy
    b_s, b_l, b_w = branch_prefix_spans(
      tokens, copy_segs, min_c, params.dspark.mix_size, random.Random(1120),
    )
    self.assertGreaterEqual(len(b_s), 2)
    prev_end = 0
    for st, ln, wt in zip(b_s, b_l, b_w):
      r = st + ln
      self.assertGreaterEqual(st, prev_end)
      prev_end = r
      self.assertGreaterEqual(ln, min_c)
      self.assertLessEqual(ln, params.dspark.mix_size)
      self.assertNotEqual(wt, tokens[r])
      # Must lie inside a DP copy interval [seg_start, seg_end].
      self.assertTrue(any(
        start <= st and r <= start + (right - left)
        for start, left, right, _ in copy_segs
      ))

    ids = torch.tensor(tokens[:-1], dtype=torch.long)
    with torch.no_grad():
      _, sel = prefill_hidden(target, ids)

    d_full  = MixDraft(params)
    d_chunk = MixDraft(params)
    d_chunk.load_state_dict(d_full.state_dict())

    short_item = {
      "selected":  sel,
      "tokens":    tokens,
      "anchors":   anchors[:8],
      "copy_segs": [],
    }
    full_item = {
      "selected":  sel,
      "tokens":    tokens,
      "anchors":   anchors,
      "copy_segs": copy_segs,
    }
    batch = [short_item, full_item]

    res_full = backward_dual_loss(
      d_full, heads, batch, random.Random(1120), stride=4, offset=1,
      chunk_anchors=64, chunk_prefix_tokens=512,
    )
    res_chunk = backward_dual_loss(
      d_chunk, heads, batch, random.Random(1120), stride=4, offset=1,
      chunk_anchors=2, chunk_prefix_tokens=8,
    )
    self.assertEqual(res_full["num_anchors"], res_chunk["num_anchors"])
    self.assertEqual(res_full["num_prefix"], res_chunk["num_prefix"])
    self.assertEqual(res_full["num_branches"], res_chunk["num_branches"])
    self.assertAlmostEqual(res_full["total"], res_chunk["total"], places=4)
    for (n1, p1), (_, p2) in zip(
      d_full.named_parameters(), d_chunk.named_parameters(),
    ):
      with self.subTest(param=n1):
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-5)

    # Batch token-mean check: unequal-length Mode A items weight by token count.
    long_no_copy = {**full_item, "copy_segs": []}
    d_s, d_l, d_both = MixDraft(params), MixDraft(params), MixDraft(params)
    d_s.load_state_dict(d_full.state_dict())
    d_l.load_state_dict(d_full.state_dict())
    d_both.load_state_dict(d_full.state_dict())
    r_s = backward_dual_loss(
      d_s, heads, [short_item], random.Random(1120), stride=4, offset=1,
      chunk_anchors=64, chunk_prefix_tokens=512,
    )
    r_l = backward_dual_loss(
      d_l, heads, [long_no_copy], random.Random(1120), stride=4, offset=1,
      chunk_anchors=64, chunk_prefix_tokens=512,
    )
    r_b = backward_dual_loss(
      d_both, heads, [short_item, long_no_copy], random.Random(1120),
      stride=4, offset=1, chunk_anchors=64, chunk_prefix_tokens=512,
    )
    na_s, na_l = r_s["num_anchors"], r_l["num_anchors"]
    self.assertLess(na_s, na_l)
    ws, wl = na_s / (na_s + na_l), na_l / (na_s + na_l)
    self.assertAlmostEqual(
      r_b["total"], ws * r_s["total"] + wl * r_l["total"], places=4,
    )
    for (n1, pb), (_, ps), (_, pl) in zip(
      d_both.named_parameters(), d_s.named_parameters(), d_l.named_parameters(),
    ):
      if pb.grad is not None:
        with self.subTest(token_mean_param=n1):
          torch.testing.assert_close(
            pb.grad, ws * ps.grad + wl * pl.grad, rtol=1e-4, atol=1e-5,
          )

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
