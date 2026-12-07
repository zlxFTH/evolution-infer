import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.l_locator import build_l_locator
from evo_infer.r_locator import build_r_locator
from evo_infer.copygen import (
  MIN_COPY, MIN_MATCH, CopyGenHeads, CopyGenSession, SuffixMatcher,
)
from evo_infer.engine.engine import LLMEngine
from evo_infer.model.qwen import QwenForCausalLM
from evo_infer.params import Cache, Model, Params, Runtime, Scheduler
from train.copygen import training_example

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
    linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_hidden_layers=4,
  )

class FixedHeads(nn.Module):
  need_final_hidden = True

  def features(self, hidden, match_len):
    return hidden

  def trigger_head(self, feat):
    return torch.tensor([0.0, math.log(1.5)])

  def log_length(self, feat):
    return torch.tensor(1000.0)

  def new_session(self, prompt_ids, max_new_tokens=None):
    return CopyGenSession(self, prompt_ids)

class CopyGenRefactorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(23)
    self.model_cfg = model_cfg()
    self.model = QwenForCausalLM(self.model_cfg).bfloat16().eval()

  def params(self):
    return Params(
      runtime=Runtime(device="cpu"),
      scheduler=Scheduler(max_num_seqs=2, max_num_batched_tokens=32),
      cache=Cache(block_size=4),
      model=self.model_cfg,
    )

  def engine(self, copy=None, l_locator=None, r_locator=None):
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=64),
      patch(
        "evo_infer.engine.engine.build_l_locator",
        return_value=l_locator,
      ),
      patch(
        "evo_infer.engine.engine.build_r_locator",
        return_value=r_locator,
      ),
    ):
      return LLMEngine(self.model, self.params(), copy=copy)

  def test_copy_gen_heads_shapes(self):
    heads = CopyGenHeads(dim=self.model_cfg.hidden_size)
    hidden = torch.randn(3, self.model_cfg.hidden_size)
    trigger, length = heads(hidden, torch.tensor([5, 6, 7]))
    self.assertEqual(trigger.shape, (3, 2))
    self.assertEqual(length.shape, (3, 1))

  def test_copygen_matches_ar(self):
    prompts = [[1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 9], [5, 6, 7]]
    count = 12
    expected = self.engine().generate(prompts, count)
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=64),
      patch(
        "evo_infer.engine.engine.CopyGenHeads",
        return_value=FixedHeads(),
      ),
    ):
      engine = LLMEngine(self.model, self.params(), copy="copygen")
      actual = engine.generate(prompts, count)
    self.assertEqual(actual, expected)

  def test_copy_locator_matches_ar(self):
    prompts = [[1] * 12 + [2, 3], [4, 5, 6]]
    count = 12
    expected = self.engine().generate(prompts, count)
    layers = (0, 1, 2, 3)
    l_locator = build_l_locator(
      d_model=self.model_cfg.hidden_size, d=8, min_copy=2,
    ).eval()
    r_locator = build_r_locator(
      d_model=self.model_cfg.hidden_size, d=8, min_copy=2,
    ).eval()
    l_locator.hidden_layers = layers
    r_locator.hidden_layers = layers
    actual = self.engine(
      "copy_locator", l_locator, r_locator,
    ).generate(prompts, count)
    self.assertEqual(actual, expected)

  def test_suffix_matcher_segment_boundaries_and_self_copy(self):
    matcher = SuffixMatcher([8, 1])
    matcher.add_segment([2, 3], seg=1)
    self.assertEqual(matcher.lengths, {})
    matcher.append(1, seg=2)
    # Match ends at the prompt boundary.
    self.assertEqual(matcher.candidates(), [])
    matcher.append(2, seg=2)
    # [1, 2] straddles the source boundary.
    self.assertEqual(matcher.longest, 1)
    self.assertEqual(matcher.candidates(), [3])
    self.assertEqual(matcher.slice_draft(0, 99), [8, 1])
    self.assertEqual(matcher.slice_draft(2, 99), [2, 3])

    matcher = SuffixMatcher([7, 8, 9, 7, 8, 10])
    matcher.append(7, seg=1)
    matcher.append(8, seg=1)
    self.assertEqual(matcher.candidates(), [2, 5])
    self.assertEqual(matcher.candidates(max_cands=1), [2])
    matcher.append(9, seg=2)
    # [7, 8, 9] straddles the target boundary.
    self.assertEqual(matcher.longest, 1)

    matcher = SuffixMatcher()
    matcher.append(11)
    # Don't match the just-appended token against itself.
    self.assertEqual(matcher.longest, 0)
    for token in (12, 13, 11, 12):
      matcher.append(token)
    self.assertEqual(matcher.candidates(), [2])
    self.assertEqual(matcher.slice_draft(2, 99), [13, 11, 12])
    self.assertEqual(matcher.fallback(12), [1, 4])

  def test_training_example_lengths_and_trigger_labels(self):
    pattern = [1, 2, 3, 4, 5]
    prompt, cot, output = pattern + [6, 7, 8], pattern + [6], [7, 8]
    ids, prompt_len, matched, lengths, gen_mask = training_example(
      dict(prompt_ids=prompt, cot_ids=cot, output_ids=output),
    )
    self.assertEqual(gen_mask, [True] * (len(cot) + len(output)))
    self.assertEqual(ids, prompt + cot + output[:-1])
    self.assertEqual(prompt_len, len(prompt))
    self.assertEqual(matched, [0, 1, 2, 3, 4, 5, 6, 1])
    self.assertEqual(lengths, [0, 5, 4, 3, 2, 1, 2, 1])
    self.assertEqual(
      [m >= MIN_MATCH and n >= MIN_COPY for m, n in zip(matched, lengths)],
      [False] * 5 + [True, True, False],
    )

    # Pick the best of multiple CoT starts, but never copy into output.
    example = training_example(
      dict(prompt_ids=[99], cot_ids=[1, 2, 1, 2, 3], output_ids=[1, 2, 3] * 2),
    )
    self.assertEqual(example[2:4], (
      [0, 0, 0, 1, 2, 0, 1, 2, 3, 1, 2], [0, 0, 0, 1, 0, 0, 2, 1, 0, 2, 1],
    ))
    # Output-to-output self-copy has only two visible source tokens at i=3.
    example = training_example(
      dict(prompt_ids=[9], cot_ids=[], output_ids=[1, 2] * 4),
    )
    self.assertEqual(
      example[2:4], ([0, 0, 0, 1, 2, 3, 4, 5], [0, 0, 0, 2, 2, 2, 2, 1]),
    )
    self.assertIsNone(
      training_example(dict(prompt_ids=[1], cot_ids=[], output_ids=[])),
    )

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
