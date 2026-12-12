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

from evo_infer.cache.cache import PagedCache, single_ctx
from evo_infer.dspark import ConfidenceScheduler, DSparkModel, verify_draft
from evo_infer.engine.engine import LLMEngine
from evo_infer.model.qwen import Qwen
from train.dspark import (
  dspark_loss, fit_sts_temperatures, train_loss, training_example,
)
from evo_infer.params import (
  Cache, DSpark, Model, Params, Runtime, Scheduler, Spec,
)

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
    linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_hidden_layers=4,
  )

def draft_params(**overrides):
  return Params(
    runtime=Runtime(device="cpu"),
    model=model_cfg(),
    spec=Spec(hidden_layers=(0, 1, 2, 3)),
    dspark=DSpark(
      block_size=4, prefix_window=16, num_layers=2, num_heads=4,
      num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8, **overrides,
    ),
  )

class SchedulerTest(unittest.TestCase):
  def test_hardware_aware_prefix_scheduling(self):
    probs = torch.tensor([[0.9, 0.8, 0.1], [0.8, 0.8, 0.9], [1.0, 1.0, 1.0]])
    scheduler = ConfidenceScheduler(0.1, 0.0, None)
    self.assertEqual(scheduler.schedule(probs, [3, 3, 1]), [2, 3, 1])
    high_cost = ConfidenceScheduler(1.0, 0.0, None)
    self.assertEqual(high_cost.schedule(probs, [3, 3, 1]), [1, 0, 1])
    very_high = ConfidenceScheduler(
      0.05, 0.0, [1.0, 1.0, 1.0, 1.0, 2.0, 3.0],
    )
    self.assertEqual(very_high.schedule(probs, [3, 3, 1]), [0, 0, 0])
    table = [1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 10.0]
    table_sched = ConfidenceScheduler(0.05, 0.0, table)
    self.assertEqual(table_sched.schedule(probs, [3, 3, 1]), [1, 0, 1])
    self.assertEqual(scheduler.schedule(probs, [0, 0, 0]), [0, 0, 0])
    # With GDN replay_cost=1.0, uncertain steps are pruned aggressively.
    gdn_sched = ConfidenceScheduler(0.05, 1.0, None)
    risky = torch.tensor([[0.99, 0.99, 0.4]])
    self.assertEqual(gdn_sched.schedule(risky, [3]), [2])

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
    self.drafter = DSparkModel(draft_params()).eval()

  def params(self, **overrides):
    values = dict(
      max_num_seqs=3, max_num_batched_tokens=16, block_size=4,
    ) | overrides
    return Params(
      runtime=Runtime(
        device="cpu", dtype=values.get("dtype", torch.bfloat16),
      ),
      scheduler=Scheduler(
        max_num_seqs=values["max_num_seqs"],
        max_num_batched_tokens=values["max_num_batched_tokens"],
      ),
      cache=Cache(block_size=values["block_size"]),
      model=values.get("model", self.model_cfg),
      spec=Spec(hidden_layers=values.get("hidden_layers", (0, 1, 2, 3))),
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
        "evo_infer.engine.drafter.DSparkModel", return_value=self.drafter,
      ),
    ):
      return LLMEngine(self.model, params=params)

  def assert_released(self, engine, num_blocks=16, num_seqs=3):
    self.assertTrue(engine.scheduler.is_finished())
    self.assertFalse(engine.drafter.states)
    blocks = engine.block_manager
    self.assertCountEqual(blocks.free_block_ids, range(num_blocks))
    self.assertCountEqual(blocks.free_gdn_ids, range(num_seqs))

  @torch.inference_mode()
  def test_packed_hidden_and_logits(self):
    layers = (3, 0)
    params = self.params(dtype=torch.float32, hidden_layers=layers)
    model = Qwen(params).eval()
    with self.limits():
      engine = LLMEngine(model, params=params)
    for prompt in self.prompts:
      engine.add_request(prompt, engine.params.runtime.max_gen_tokens)
    seqs, is_prefill = engine.scheduler.schedule()

    def forward(last_only):
      positions, ids, ctx = engine._pack(seqs, is_prefill)
      return model(positions, ids, engine.cache, last_only, ctx)

    full, hidden, selected = forward(False)
    last, hidden_last, hiddens = forward(True)
    packed_len = sum(map(len, self.prompts))
    self.assertEqual(full.shape, (packed_len, self.model_cfg.vocab_size))
    self.assertEqual(hidden.shape, (packed_len, self.model_cfg.hidden_size))
    torch.testing.assert_close(last, full[[4, 6, 10]])
    torch.testing.assert_close(hidden_last, hidden, rtol=0, atol=0)
    torch.testing.assert_close(selected, hiddens, rtol=0, atol=0)
    start = 0
    block_size = params.cache.block_size
    for prompt in self.prompts:
      n = len(prompt)
      pages = (n + block_size - 1) // block_size
      cache = PagedCache(pages, params)
      cache.reset_gdn(0)
      ctx = single_ctx(n, block_size, params.runtime.device)
      _, _, single = model(
        torch.arange(n), torch.tensor(prompt), cache, False, ctx,
      )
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
    ):
      self.assertEqual(engine.step(), [])
    self.assertEqual([
      (c.args[4].q_lens, c.args[3])
      for c in forward.call_args_list
    ], [([3, 5, 1], False)])
    self.assertEqual(
      [c.args[3].q_lens for c in backbone.call_args_list],
      [[3, 5, 1], [2]],
    )
    restore.assert_called_once()
    self.assertEqual(restore.call_args.args[0], [seqs[1].gdn_id])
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
    result = drafts, torch.ones(n, self.drafter.params.dspark.block_size), None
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
    overrides = dict(num_kvcache_blocks=4, max_num_batched_tokens=4)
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

    def fake_auto(p):
      order.append("auto_num_blocks")
      return 16

    with (
      patch("evo_infer.engine.engine.build_drafter", side_effect=fake_build),
      patch("evo_infer.engine.engine.auto_num_blocks", side_effect=fake_auto),
    ):
      LLMEngine(self.model, params=params)
    self.assertEqual(order, ["drafter", "auto_num_blocks"])

class ModelTest(unittest.TestCase):
  @torch.inference_mode()
  def test_greedy_drafts_match_forward_train(self):
    torch.manual_seed(18)
    params = draft_params()
    m, s, d = params.model, params.spec, params.dspark
    drafter = DSparkModel(params).eval()
    embed_tokens = torch.nn.Embedding(m.vocab_size, m.hidden_size)
    lm_head = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
    t_len = 7
    prefix = tuple(
      torch.randn(t_len, m.hidden_size) for _ in s.hidden_layers
    )
    starts = torch.tensor([3, 5])
    start_toks = torch.tensor([1, 2])
    pos = torch.arange(t_len)
    ctx_all = drafter.encode_context(prefix, pos)
    kvs = [
      [(k[:int(a)], v[:int(a)]) for k, v in ctx_all]
      for a in starts
    ]
    c_max = int(starts.max().item())
    padded = tuple(
      (
        torch.stack([
          torch.nn.functional.pad(
            kv[l][0], (0, 0, 0, 0, 0, c_max - kv[l][0].size(0)),
          )
          for kv in kvs
        ]),
        torch.stack([
          torch.nn.functional.pad(
            kv[l][1], (0, 0, 0, 0, 0, c_max - kv[l][1].size(0)),
          )
          for kv in kvs
        ]),
      )
      for l in range(d.num_layers)
    )
    tokens, confidence, probs = drafter.draft(
      padded, starts, start_toks, embed_tokens, lm_head, 0.0,
    )
    self.assertIsNone(probs)
    logits, expected_conf = drafter.forward_train(
      prefix, starts, start_toks, torch.tensor(tokens),
      embed_tokens, lm_head,
    )
    self.assertEqual(logits.shape, (2, d.block_size, m.vocab_size))
    self.assertEqual(confidence.shape, (2, d.block_size))
    torch.testing.assert_close(
      confidence, expected_conf, rtol=1e-4, atol=1e-4,
    )
    self.assertEqual(tokens, logits.argmax(dim=-1).tolist())

  @torch.inference_mode()
  def test_forward_train_has_no_future_leakage(self):
    torch.manual_seed(7)
    params = draft_params()
    m, s = params.model, params.spec
    drafter = DSparkModel(params).eval()
    embed_tokens = torch.nn.Embedding(m.vocab_size, m.hidden_size)
    lm_head = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
    prefix = tuple(torch.randn(8, m.hidden_size) for _ in s.hidden_layers)
    perturbed = tuple(h.clone() for h in prefix)
    for h in perturbed:
      h[4:].add_(10.0)
    anchors = torch.tensor([4, 6])
    toks = torch.tensor([1, 2])
    tgt = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
    l1, c1 = drafter.forward_train(
      prefix, anchors, toks, tgt, embed_tokens, lm_head,
    )
    l2, c2 = drafter.forward_train(
      perturbed, anchors, toks, tgt, embed_tokens, lm_head,
    )
    torch.testing.assert_close(l1[0], l2[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(c1[0], c2[0], rtol=1e-5, atol=1e-5)

  @torch.inference_mode()
  def test_verify_prefix_matches_single_branch_and_is_causal(self):
    torch.manual_seed(31)
    params = draft_params()
    m, s = params.model, params.spec
    drafter = DSparkModel(params).eval()
    embed_tokens = torch.nn.Embedding(m.vocab_size, m.hidden_size)
    lm_head = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
    ctx_len = 6
    prefix = tuple(torch.randn(ctx_len, m.hidden_size) for _ in s.hidden_layers)
    ctx_all = drafter.encode_context(prefix, torch.arange(ctx_len))
    ctx_kvs = tuple((k[None], v[None]) for k, v in ctx_all)

    branch = [3, 4, 5, 6, 7]
    pref_t = torch.tensor([1] + branch, dtype=torch.long)
    p_lin = drafter.verify_prefix(
      ctx_kvs, ctx_len, pref_t, embed_tokens, lm_head,
    )
    _, b_probs = drafter.evaluate_branches(
      ctx_kvs, ctx_len, 1, [branch], embed_tokens, lm_head,
    )
    torch.testing.assert_close(p_lin, b_probs[0], rtol=1e-4, atol=1e-4)

    # Perturbing token at step 3 must not alter verify_prefix for steps 0..2.
    alt_t = pref_t.clone()
    alt_t[4] = (alt_t[4] + 1) % m.vocab_size
    p_alt = drafter.verify_prefix(
      ctx_kvs, ctx_len, alt_t, embed_tokens, lm_head,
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
    temps = fit_sts_temperatures(logits, accepts, steps=150, lr=0.1)
    after = torch.nn.functional.binary_cross_entropy(
      (logits / temps).sigmoid().cumprod(dim=1).clamp(1e-6, 1 - 1e-6), surv,
    )
    self.assertTrue((temps > 1.0).all().item())
    self.assertLess(after.item(), before.item())

class TrainTest(unittest.TestCase):
  def test_distillation_gradients_reach_all_draft_parameters(self):
    torch.manual_seed(12)
    target = Qwen(Params(
      runtime=Runtime(device="cpu"), model=model_cfg(),
      spec=Spec(hidden_layers=(0, 1, 2, 3)),
    )).eval()
    target.requires_grad_(False)
    drafter = DSparkModel(draft_params())
    row = {
      "prompt_ids": [1, 2], "cot_ids": [3, 4], "output_ids": list(range(5, 14)),
    }
    example = training_example(row, drafter.params.dspark.block_size)
    loss = train_loss(target, drafter, example, random.Random(43), 2)
    self.assertTrue(loss.isfinite().item())
    loss.backward()
    for name, param in drafter.named_parameters():
      with self.subTest(param=name):
        self.assertTrue(param.grad.isfinite().all().item())
        self.assertGreater(param.grad.abs().sum().item(), 0)
    self.assertTrue(all(p.grad is None for p in target.parameters()))

  def test_weighted_loss_and_detached_confidence_label(self):
    params = draft_params(tv_weight=0)
    logits = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], requires_grad=True)
    labels = torch.tensor([[0, 0]])
    conf = torch.full((1, 2), 0.8, requires_grad=True)
    teacher = torch.zeros_like(logits, requires_grad=True)
    baseline = dspark_loss(logits, conf, teacher, labels, params)
    grad, conf_grad, teacher_grad = torch.autograd.grad(
      baseline, (logits, conf, teacher), allow_unused=True,
    )
    self.assertTrue(conf_grad.isfinite().all().item())
    self.assertTrue((conf_grad != 0).all().item())
    self.assertIsNone(teacher_grad)
    params.dspark.conf_weight = 0
    ce = dspark_loss(logits, conf, teacher, labels, params)
    ce_grad, = torch.autograd.grad(ce, (logits,))
    torch.testing.assert_close(ce_grad, grad, atol=0, rtol=0)
    decay = torch.tensor(-1 / params.dspark.loss_decay_gamma).exp()
    torch.testing.assert_close(ce_grad[:, 1], ce_grad[:, 0] * decay)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
