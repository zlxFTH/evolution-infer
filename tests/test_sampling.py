import unittest
from unittest.mock import patch

import torch

from evo_infer.engine.engine import LLMEngine
from evo_infer.engine.sampling import sample_token, sample_tokens, verify_draft
from evo_infer.model.qwen import Qwen
from evo_infer.params import (
  Cache, DSpark, Model, Params, Runtime, SPEC_MODES, Scheduler, Spec,
)

def tiny_model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
    linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, eos_token_id=63, num_hidden_layers=4,
  )

class SamplingUnitTest(unittest.TestCase):
  def test_runtime_temperature_default_and_validation(self):
    self.assertEqual(Runtime().temperature, 0.0)
    self.assertEqual(Runtime(temperature=0.7).temperature, 0.7)
    with self.assertRaises(AssertionError):
      Runtime(temperature=-0.1)

  def test_tiny_positive_temperature_is_finite(self):
    logits = torch.tensor([0.1, 2.5, -1.0, 0.3])
    self.assertEqual(sample_token(logits, 1e-20), 1)
    toks, probs = sample_tokens(logits[None], 1e-20)
    self.assertEqual(toks.tolist(), [1])
    self.assertTrue(torch.isfinite(probs).all())

  def test_lossless_verify_with_draft_distribution(self):
    torch.manual_seed(123)
    temp = 0.8
    target_logits = torch.tensor([
      [1.2, 0.4, -0.5, 0.9, -0.1],
      [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    draft_logits = torch.tensor([[0.1, 1.5, 0.3, -0.2, 0.6]])
    q = (draft_logits / temp).softmax(dim=-1)
    expected = (target_logits[0] / temp).softmax(dim=-1)

    counts = torch.zeros(5)
    trials = 15000
    for _ in range(trials):
      d_tok = int(torch.multinomial(q[0], 1).item())
      out, _ = verify_draft(target_logits, [d_tok], q, temp)
      counts[out[0]] += 1
    empirical = counts / trials
    self.assertLess((empirical - expected).abs().max().item(), 0.02)

  def test_lossless_verify_with_deterministic_copy_draft(self):
    torch.manual_seed(456)
    temp = 0.9
    target_logits = torch.tensor([
      [1.1, -0.3, 0.8, 0.2, -0.7],
      [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    expected = (target_logits[0] / temp).softmax(dim=-1)

    counts = torch.zeros(5)
    trials = 15000
    for _ in range(trials):
      out, _ = verify_draft(target_logits, [2], None, temp)
      counts[out[0]] += 1
    empirical = counts / trials
    self.assertLess((empirical - expected).abs().max().item(), 0.02)

  def test_verify_all_accepted_returns_bonus(self):
    torch.manual_seed(7)
    logits = torch.tensor([
      [20.0, -20.0, -20.0],
      [-20.0, 20.0, -20.0],
      [-20.0, -20.0, 20.0],
    ])
    out, accepted = verify_draft(logits, [0, 1], None, 0.5)
    self.assertEqual(accepted, 2)
    self.assertEqual(out, [0, 1, 2])

class EngineTemperatureTest(unittest.TestCase):
  def _make_params(self, mode, temperature):
    return Params(
      runtime=Runtime(
        device="cpu", dtype=torch.float32, temperature=temperature,
      ),
      scheduler=Scheduler(max_num_seqs=3, max_num_batched_tokens=32),
      cache=Cache(block_size=4),
      model=tiny_model_cfg(),
      spec=Spec(mode=mode, locator_dim=16, min_copy=3, hidden_layers=(1, 3)),
      dspark=DSpark(
        block_size=4, prefix_window=16, num_layers=2, num_heads=4,
        num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
      ),
    )

  def test_all_spec_modes_run_with_positive_temperature(self):
    torch.manual_seed(11)
    base_params = self._make_params("none", 0.0)
    model = Qwen(base_params).eval()
    prompts = [[1, 2, 3, 4, 1, 2, 3, 4], [5, 6, 7, 5, 6]]

    with patch("evo_infer.engine.engine.auto_num_blocks", return_value=32):
      for mode in SPEC_MODES:
        with self.subTest(mode=mode):
          params = self._make_params(mode, 0.8)
          engine = LLMEngine(model, params)
          torch.manual_seed(100)
          out_a = engine.generate(prompts, 8)
          torch.manual_seed(200)
          out_b = engine.generate(prompts, 8)
          self.assertEqual(len(out_a), len(prompts))
          for seq_out in out_a + out_b:
            self.assertGreater(len(seq_out), 0)
            self.assertLessEqual(len(seq_out), 8)
          self.assertNotEqual(out_a, out_b)

if __name__ == "__main__":
  unittest.main()
