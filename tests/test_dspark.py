import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import evo_infer.model.constant as constant
from evo_infer.dspark import (
  ConfidenceScheduler, DSparkConfig, DSparkModel, verify_draft,
)
from evo_infer.engine.engine import LLMEngine
from evo_infer.model.qwen import QwenForCausalLM
from train.dspark import dspark_loss, train_loss, training_example
from evo_infer.params import Cache, Params, Runtime, Scheduler

DIMS = dict(
  hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
  num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
  linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
  vocab_size=64, num_hidden_layers=4, qk_dim=8, v_dim=24, conv_dim=40,
  kv_shape=(2, 8), conv_shape=(40, 3), recur_shape=(6, 4, 4),
)

class MiniModelTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    patcher = patch.multiple(constant, **DIMS)
    patcher.start()
    cls.addClassCleanup(patcher.stop)

def draft_config():
  return DSparkConfig(
    block_size=4, hidden_size=32, draft_dim=16, num_heads=4, markov_rank=8,
    vocab_size=64, hidden_layers=(0, 1, 2, 3),
  )

class SchedulerTest(MiniModelTest):
  def test_global_priority_min_survival_and_limits(self):
    probs = torch.tensor([[0.9, 0.8, 0.1], [0.8, 0.8, 0.9], [1, 1, 1]])
    scheduler = ConfidenceScheduler(max_verify_tokens=4, min_survival=0.1)
    self.assertEqual(scheduler.schedule(probs, [3, 3, 1]), [2, 1, 1])
    scheduler.max_verify_tokens = 10
    self.assertEqual(scheduler.schedule(probs, [3, 3, 1]), [2, 3, 1])
    self.assertEqual(scheduler.schedule(probs, [3, 0, 2]), [2, 0, 2])
    scheduler.max_verify_tokens = 1
    self.assertEqual(scheduler.schedule(probs, [0, 0, 3]), [0, 0, 1])

class VerifyTest(MiniModelTest):
  def test_greedy_prefix_and_bonus(self):
    logits = torch.eye(3)
    self.assertEqual(verify_draft(logits, [0, 1]), ([0, 1, 2], 2))
    self.assertEqual(verify_draft(logits, [0, 2]), ([0, 1], 1))
    self.assertEqual(verify_draft(logits, [1, 2]), ([0], 0))
    self.assertEqual(verify_draft(logits, []), ([0], 0))

class EngineTest(MiniModelTest):
  prompts = [[1, 2, 3, 4, 5], [6, 3], [8, 7, 5, 3]]

  def setUp(self):
    torch.manual_seed(23)
    self.model = QwenForCausalLM(chunked_gdn=True).bfloat16().eval()
    self.drafter = DSparkModel(draft_config()).eval()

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
    with self.limits(**overrides):
      return LLMEngine(
        self.model, params=self.params(**overrides), dspark=self.drafter,
      )

  def assert_released(self, engine, num_blocks=16, num_seqs=3):
    self.assertTrue(engine.scheduler.is_finished())
    self.assertFalse(engine.dspark_drafter.anchor_hiddens)
    blocks = engine.block_manager
    self.assertCountEqual(blocks.free_block_ids, range(num_blocks))
    self.assertCountEqual(blocks.free_gdn_slots, range(num_seqs))

  @torch.inference_mode()
  def test_packed_hidden_and_logits(self):
    self.model.float()
    engine = self.base(dtype=torch.float32)
    for prompt in self.prompts:
      engine.add_request(prompt)
    seqs, is_prefill = engine.scheduler.schedule()

    def forward(**kwargs):
      positions, ids, ctx = engine._pack(seqs, is_prefill)
      return self.model(positions, ids, engine.cache, batch_ctx=ctx, **kwargs)

    layers = (3, 0)
    full, selected = forward(hidden_layers=layers)
    last, hiddens = forward(hidden_layers=layers, logits_to_keep=1)
    logits, hidden, both = forward(
      hidden_layers=layers, return_hidden=True, logits_to_keep=1,
    )
    packed_len = sum(map(len, self.prompts))
    self.assertEqual(full.shape, (packed_len, self.drafter.cfg.vocab_size))
    self.assertEqual(hidden.shape, (packed_len, self.drafter.cfg.hidden_size))
    torch.testing.assert_close(last, full[[4, 6, 10]])
    torch.testing.assert_close(logits, last, rtol=0, atol=0)
    torch.testing.assert_close(selected, hiddens, rtol=0, atol=0)
    torch.testing.assert_close(both, selected, rtol=0, atol=0)
    start = 0
    for prompt in self.prompts:
      _, single = self.model(
        torch.arange(len(prompt)), torch.tensor(prompt), None,
        hidden_layers=layers,
      )
      packed = tuple(h[start:start + len(prompt)] for h in selected)
      torch.testing.assert_close(packed, single)
      start += len(prompt)

  def test_full_accept_partial_replay_and_confidence_truncation(self):
    engine = self.engine()
    expected = self.base().generate(self.prompts, max_tokens=8)
    seqs = [engine.add_request(prompt, max_tokens=8) for prompt in self.prompts]
    engine.step()
    drafts = [output[1:5] for output in expected]
    drafts[1][1] = (drafts[1][1] + 1) % self.drafter.cfg.vocab_size
    confidence = torch.tensor([[1, 1, 0.01, 1], [1, 1, 1, 1], [0.01, 1, 1, 1]])
    with (
      patch.object(self.drafter, "draft", return_value=(drafts, confidence)),
      patch.object(self.model, "forward", wraps=self.model.forward) as forward,
      patch.object(
        engine.cache, "restore_gdn", wraps=engine.cache.restore_gdn,
      ) as restore,
    ):
      self.assertEqual(engine.step(), [])
    self.assertEqual([
      (c.kwargs["batch_ctx"].seqlens_q, c.kwargs["logits_to_keep"])
      for c in forward.call_args_list
    ], [([3, 5, 1], 0), ([2], 1)])
    restore.assert_called_once()
    self.assertEqual(restore.call_args.args[0], [seqs[1].gdn_slot])
    self.assertEqual([s.num_completion_tokens for s in seqs], [4, 3, 2])
    for seq in seqs:
      self.assertEqual(seq.num_cached_tokens, seq.num_tokens - 1)
      self.assertEqual(len(seq.block_table), (seq.num_cached_tokens + 3) // 4)
    while not engine.scheduler.is_finished():
      engine.step()
    self.assertEqual([s.completion_token_ids for s in seqs], expected)
    self.assert_released(engine)

  def test_eos_inside_an_accepted_prefix(self):
    count = 8
    full = self.base().generate(self.prompts, max_tokens=count)
    output = full[0]
    eos = next(token for token in output[1:4] if token != output[0])
    engine = self.engine()
    with patch.object(constant, "eos_token_id", eos):
      expected = self.base().generate(self.prompts, max_tokens=count)
      seqs = [engine.add_request(p, max_tokens=count) for p in self.prompts]
      engine.step()
      self.assertIn(seqs[0], engine.scheduler.running)
      outputs = dict(zip(seqs, full))
      drafts = [outputs[seq][1:5] for seq in engine.scheduler.running]
      n = len(drafts)
      result = drafts, torch.ones(n, self.drafter.cfg.block_size)
      with patch.object(self.drafter, "draft", return_value=result):
        self.assertIn(seqs[0], engine.step())
      self.assertEqual(
        seqs[0].completion_token_ids, output[:output.index(eos) + 1],
      )
      while not engine.scheduler.is_finished():
        engine.step()
      self.assertEqual([s.completion_token_ids for s in seqs], expected)
      self.assert_released(engine)

  def test_kv_pressure_chunked_prefill_and_preemption(self):
    overrides = dict(num_kvcache_blocks=4, max_num_batched_tokens=4)
    prompts = self.prompts[:2]
    count = 7
    expected = self.base(**overrides).generate(prompts, max_tokens=count)
    engine = self.engine(**overrides)
    engine.dspark_drafter.conf_scheduler.min_survival = 0
    scheduler = engine.scheduler
    with patch.object(scheduler, "preempt", wraps=scheduler.preempt) as evict:
      actual = engine.generate(prompts, max_tokens=count)
    evict.assert_called()
    self.assertEqual(actual, expected)
    self.assert_released(engine, num_blocks=4)

class ModelTest(MiniModelTest):
  @torch.inference_mode()
  def test_greedy_drafts_match_teacher_forced_logits(self):
    torch.manual_seed(18)
    cfg = draft_config()
    drafter = DSparkModel(cfg).eval()
    hiddens = tuple(torch.randn(2, cfg.hidden_size) for _ in cfg.hidden_layers)
    anchor = torch.tensor([1, 2])
    tokens, confidence = drafter.draft(hiddens, anchor)
    logits, expected_conf = drafter.forward_train(
      hiddens, anchor, torch.tensor(tokens),
    )
    self.assertEqual(logits.shape, (2, cfg.block_size, cfg.vocab_size))
    self.assertEqual(confidence.shape, (2, cfg.block_size))
    torch.testing.assert_close(confidence, expected_conf, rtol=0, atol=0)
    self.assertEqual(tokens, logits.argmax(dim=-1).tolist())

class TrainTest(MiniModelTest):
  def test_distillation_gradients_reach_all_draft_parameters(self):
    torch.manual_seed(12)
    target = QwenForCausalLM().bfloat16().eval().requires_grad_(False)
    drafter = DSparkModel(draft_config())
    row = {
      "prompt_ids": [1, 2], "cot_ids": [3, 4], "output_ids": list(range(5, 14)),
    }
    example = training_example(row, drafter.cfg.block_size)
    loss = train_loss(target, drafter, example, random.Random(43), 2)
    self.assertTrue(loss.isfinite().item())
    loss.backward()
    for name, param in drafter.named_parameters():
      with self.subTest(param=name):
        self.assertTrue(param.grad.isfinite().all().item())
        self.assertGreater(param.grad.abs().sum().item(), 0)
    self.assertTrue(all(p.grad is None for p in target.parameters()))

  def test_weighted_loss_and_detached_confidence_label(self):
    cfg = draft_config()
    cfg.tv_weight = 0
    logits = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], requires_grad=True)
    labels = torch.tensor([[0, 0]])
    conf = torch.full((1, 2), 0.8, requires_grad=True)
    teacher = torch.zeros_like(logits, requires_grad=True)
    baseline = dspark_loss(logits, conf, teacher, labels, cfg)
    grad, conf_grad, teacher_grad = torch.autograd.grad(
      baseline, (logits, conf, teacher), allow_unused=True,
    )
    self.assertTrue(conf_grad.isfinite().all().item())
    self.assertTrue((conf_grad != 0).all().item())
    self.assertIsNone(teacher_grad)
    cfg.conf_weight = 0
    ce = dspark_loss(logits, conf, teacher, labels, cfg)
    ce_grad, = torch.autograd.grad(ce, (logits,))
    torch.testing.assert_close(ce_grad, grad, atol=0, rtol=0)
    decay = torch.tensor(-1 / cfg.loss_decay_gamma).exp()
    torch.testing.assert_close(ce_grad[:, 1], ce_grad[:, 0] * decay)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
