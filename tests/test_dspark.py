import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import infer.model.constant as constant

with patch.multiple(
  constant, hidden_size=32, intermediate_size=48, max_positions=128,
  rotary_dim=4, num_heads=4, num_kv_heads=2, head_dim=8,
  linear_num_kernel=4, linear_num_kq_heads=2,
  linear_num_v_heads=6, linear_head_dim=4,
  block=4, vocab_size=64, num_hidden_layers=4,
  qk_dim=8, v_dim=24, conv_dim=40,
  kv_shape=(2, 8), conv_shape=(40, 3), recur_shape=(6, 4, 4),
):
  from dspark import ConfidenceScheduler, DSparkConfig, DSparkEngine
  from dspark import DSparkModel, verify_draft
  from dspark.train import dspark_loss, train_loss, training_example
  from infer import EngineConfig, LLM, LLMEngine, SamplingParams

def draft_config():
  return DSparkConfig(
    block_size=4, hidden_size=32, draft_dim=16, num_heads=4, markov_rank=8,
    vocab_size=64, hidden_layers=(0, 1, 2, 3),
  )

class SchedulerTest(unittest.TestCase):
  def test_global_priority_min_survival_and_limits(self):
    probs = torch.tensor([[0.9, 0.8, 0.1], [0.8, 0.8, 0.9], [1, 1, 1]])
    scheduler = ConfidenceScheduler(max_verify_tokens=4, min_survival=0.1)
    self.assertEqual(scheduler.schedule(probs, [3, 3, 1]), [2, 1, 1])
    scheduler.max_verify_tokens = 10
    self.assertEqual(scheduler.schedule(probs, [3, 3, 1]), [2, 3, 1])
    self.assertEqual(scheduler.schedule(probs, [3, 0, 2]), [2, 0, 2])
    scheduler.max_verify_tokens = 1
    self.assertEqual(scheduler.schedule(probs, [0, 0, 3]), [0, 0, 1])

class VerifyTest(unittest.TestCase):
  def test_greedy_prefix_and_bonus(self):
    logits = torch.eye(3)
    greedy = SamplingParams()
    self.assertEqual(verify_draft(logits, [0, 1], greedy), ([0, 1, 2], 2))
    self.assertEqual(verify_draft(logits, [0, 2], greedy), ([0, 1], 1))
    self.assertEqual(verify_draft(logits, [1, 2], greedy), ([0], 0))
    self.assertEqual(verify_draft(logits, [], greedy), ([0], 0))

  def test_stochastic_correction_is_unbiased(self):
    sampling = SamplingParams(
      temperature=0.8, top_k=3, top_p=0.9,
      generator=torch.Generator().manual_seed(42),
    )
    logits = torch.tensor([[1.0, 0.7, 0.2, -1.0], [0.0, 0.1, 1.0, 1.2]])
    p = sampling.probs(logits[0])
    q = sampling.probs(torch.tensor([0.2, 1.0, -1.0, 0.7]))
    count = torch.zeros_like(p)
    bonus = torch.zeros_like(p)
    samples = 20_000
    accepted = 0
    for proposal in q.multinomial(samples, True, generator=sampling.generator):
      emitted, n = verify_draft(logits, [proposal.item()], sampling, [q])
      count[emitted[0]] += 1
      accepted += n
      if n:
        bonus[emitted[1]] += 1
    self.assertGreater(accepted, 0)
    self.assertLess(accepted, samples)
    self.assertLess(0.5 * (count / samples - p).abs().sum().item(), 0.02)
    error = (bonus / accepted - sampling.probs(logits[1])).abs().sum()
    self.assertLess(0.5 * error.item(), 0.02)

class EngineTest(unittest.TestCase):
  prompts = [[1, 2, 3, 4, 5], [6, 3], [8, 7, 5, 3]]

  def setUp(self):
    torch.manual_seed(23)
    self.model = LLM(chunked_gdn=True).bfloat16().eval()
    self.drafter = DSparkModel(draft_config()).eval()
    self.config = EngineConfig(
      max_num_seqs=3, max_num_batched_tokens=16,
      num_kvcache_blocks=16, block_size=4,
    )

  def base(self, eos=None):
    return LLMEngine(self.model, self.config, eos_token_id=eos, device="cpu")

  def engine(self, eos=None, confidence=None):
    return DSparkEngine(
      self.model, self.drafter, self.config, confidence, eos, device="cpu",
    )

  def assert_released(self, engine):
    self.assertTrue(engine.scheduler.is_finished())
    self.assertFalse(engine.anchor_hiddens)
    blocks = engine.block_manager
    self.assertCountEqual(
      blocks.free_block_ids, range(self.config.num_kvcache_blocks),
    )
    self.assertCountEqual(
      blocks.free_gdn_slots, range(self.config.max_num_seqs),
    )

  @torch.inference_mode()
  def test_packed_hidden_and_logits(self):
    self.model.float()
    engine = self.base()
    for prompt in self.prompts:
      engine.add_request(prompt)
    seqs, is_prefill = engine.scheduler.schedule()

    def forward(**kwargs):
      positions, ids, ctx = engine._pack(seqs, is_prefill)
      return self.model(positions, ids, engine.cache, batch_ctx=ctx, **kwargs)

    layers = (3, 0)
    full, selected = forward(hidden_layers=layers)
    last, hiddens = forward(hidden_layers=layers, logits_to_keep=1)
    logits, hidden = forward(return_hidden=True, logits_to_keep=1)
    packed_len = sum(map(len, self.prompts))
    self.assertEqual(full.shape, (packed_len, self.drafter.cfg.vocab_size))
    self.assertEqual(hidden.shape, (packed_len, self.drafter.cfg.hidden_size))
    torch.testing.assert_close(last, full[[4, 6, 10]])
    torch.testing.assert_close(logits, last, rtol=0, atol=0)
    torch.testing.assert_close(selected, hiddens, rtol=0, atol=0)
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
    ignore_probs = [None] * len(seqs)
    with (
      patch.object(self.drafter, "draft", return_value=(
        drafts, ignore_probs, confidence,
      )),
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
    expected = self.base(eos).generate(self.prompts, max_tokens=count)
    engine = self.engine(eos)
    seqs = [engine.add_request(p, max_tokens=count) for p in self.prompts]
    engine.step()
    self.assertIn(seqs[0], engine.scheduler.running)
    outputs = dict(zip(seqs, full))
    drafts = [outputs[seq][1:5] for seq in engine.scheduler.running]
    n = len(drafts)
    result = drafts, [None] * n, torch.ones(n, self.drafter.cfg.block_size)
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
    self.config.num_kvcache_blocks = 4
    self.config.max_num_batched_tokens = 4
    prompts = self.prompts[:2]
    count = 7
    expected = self.base().generate(prompts, max_tokens=count)
    engine = self.engine(confidence=ConfidenceScheduler(min_survival=0))
    scheduler = engine.scheduler
    with patch.object(scheduler, "preempt", wraps=scheduler.preempt) as evict:
      actual = engine.generate(prompts, max_tokens=count)
    evict.assert_called()
    self.assertEqual(actual, expected)
    self.assert_released(engine)

  def test_concurrent_sampling(self):
    self.config.max_num_seqs = 2
    samplings = [
      SamplingParams(
        temperature=0.8, top_k=16, top_p=0.95,
        generator=torch.Generator().manual_seed(i),
      ) for i in range(len(self.prompts))
    ]
    engine = self.engine()
    actual = engine.generate(self.prompts, samplings, max_tokens=7)
    self.assertEqual([len(output) for output in actual], [7, 7, 7])
    self.assert_released(engine)

class ModelTest(unittest.TestCase):
  @torch.inference_mode()
  def test_proposal_distributions_match_teacher_forced_logits(self):
    torch.manual_seed(18)
    cfg = draft_config()
    drafter = DSparkModel(cfg).eval()
    hiddens = tuple(torch.randn(2, cfg.hidden_size) for _ in cfg.hidden_layers)
    anchor = torch.tensor([1, 2])
    samplings = [SamplingParams(), SamplingParams(
      temperature=0.8, top_k=12, top_p=0.7,
      generator=torch.Generator().manual_seed(24),
    )]
    tokens, probs, confidence = drafter.draft(hiddens, anchor, samplings)
    logits, expected_conf = drafter.forward_train(
      hiddens, anchor, torch.tensor(tokens),
    )
    self.assertEqual(logits.shape, (2, cfg.block_size, cfg.vocab_size))
    self.assertEqual(confidence.shape, (2, cfg.block_size))
    torch.testing.assert_close(confidence, expected_conf, rtol=0, atol=0)
    self.assertIsNone(probs[0])
    self.assertEqual(tokens[0], logits[0].argmax(dim=-1).tolist())
    for pos, q in enumerate(probs[1]):
      torch.testing.assert_close(q, samplings[1].probs(logits[1, pos]))
      self.assertGreater(q[tokens[1][pos]], 0)

class TrainTest(unittest.TestCase):
  def test_distillation_gradients_reach_all_draft_parameters(self):
    torch.manual_seed(12)
    target = LLM().bfloat16().eval().requires_grad_(False)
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
