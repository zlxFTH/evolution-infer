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

from evo_infer.copygen import CopyGenHeads, CopyGenSession, SuffixMatcher
from evo_infer.engine.engine import LLMEngine
from evo_infer.l_locator import LLocator
from evo_infer.model.qwen import Qwen
from evo_infer.params import (
  Cache, CopyGen as CGParams, LLocator as LParams, Model, Params, Runtime,
  Scheduler, Spec,
)
from evo_infer.r_locator import RLocator
from train.copygen import copygen_labels

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
    linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_hidden_layers=4,
  )

class FixedHeads(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params

  def features(self, hidden, match_len):
    return hidden

  def trigger_head(self, feat):
    return torch.tensor([0.0, math.log(1.5)])

  def log_length(self, feat):
    return torch.tensor(1000.0)

class CopyGenRefactorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(23)
    self.model_cfg = model_cfg()
    self.model     = Qwen(self.params()).eval()

  def params(self):
    return Params(
      runtime=Runtime(device="cpu"),
      scheduler=Scheduler(max_num_seqs=2, max_num_batched_tokens=32),
      cache=Cache(block_size=4),
      model=self.model_cfg,
      spec=Spec(hidden_layers=(0, 1, 2, 3)),
    )

  def engine(self, mode="none", l_locator=None, r_locator=None):
    params = self.params()
    params.spec.mode = mode
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=64),
      patch("evo_infer.engine.engine.LLocator", return_value=l_locator),
      patch("evo_infer.engine.engine.RLocator", return_value=r_locator),
    ):
      return LLMEngine(self.model, params)

  def test_copy_gen_heads_shapes(self):
    heads  = CopyGenHeads(self.params())
    hidden = torch.randn(3, self.model_cfg.hidden_size)
    trigger, length = heads(hidden, torch.tensor([5, 6, 7]))
    self.assertEqual(trigger.shape, (3, 2))
    self.assertEqual(length.shape, (3, 1))

  def test_copygen_matches_ar(self):
    prompts  = [[1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 9], [5, 6, 7]]
    count    = 12
    expected = self.engine().generate(prompts, count)
    params   = self.params()
    params.spec.mode = "copygen"
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=64),
      patch(
        "evo_infer.engine.engine.CopyGenHeads",
        return_value=FixedHeads(params),
      ),
    ):
      actual = LLMEngine(self.model, params).generate(prompts, count)
    self.assertEqual(actual, expected)

  def test_copy_locator_matches_ar(self):
    prompts    = [[1] * 12 + [2, 3], [4, 5, 6]]
    count      = 12
    expected   = self.engine().generate(prompts, count)
    loc_params = Params(
      model=self.model_cfg,
      spec=Spec(locator_dim=8, min_copy=2),
      l_locator=LParams(n_heads=4, n_kv_heads=2),
    )
    l_locator = LLocator(loc_params).eval()
    r_locator = RLocator(loc_params).eval()
    actual = self.engine(
      "copy_locator", l_locator, r_locator,
    ).generate(prompts, count)
    self.assertEqual(actual, expected)

  def test_suffix_matcher_flat_and_self_copy(self):
    matcher = SuffixMatcher([7, 8, 9, 7, 8, 10])
    matcher.append(7)
    matcher.append(8)
    self.assertEqual(matcher.longest, 2)
    self.assertEqual(matcher.candidates(8), [2, 5])
    self.assertEqual(matcher.candidates(1), [2])

    matcher.add_context([1, 2])
    self.assertEqual(matcher.longest, 0)
    self.assertEqual(matcher.lengths, {})

    matcher = SuffixMatcher(())
    matcher.append(11)
    self.assertEqual(matcher.longest, 0)
    for token in (12, 13, 11, 12):
      matcher.append(token)
    self.assertEqual(matcher.candidates(8), [2])

  def test_session_no_fallback_on_mismatch(self):
    params = Params(
      model=self.model_cfg,
      spec=Spec(min_copy=2),
      copygen=CGParams(min_match=2, max_candidates=8),
    )
    heads = FixedHeads(params)
    sess  = CopyGenSession(heads, [1, 2, 3, 4, 5, 9, 8, 7])
    h     = torch.zeros(self.model_cfg.hidden_size)
    sess.commit([1, 2, 3, 4, 5, 9, 8, 7, 1, 2], h)
    # Suffix [1, 2] expects next_id=3; passing 9 must NOT fallback to pos 5.
    self.assertEqual(sess.propose(9, 10), [])
    self.assertEqual(sess.propose(3, 10), [3, 4, 5, 9, 8, 7, 1, 2])

  def test_copygen_labels_alignment_and_self_copy(self):
    pat    = [1, 2, 3, 4, 5]
    prompt = pat + [6, 7, 8, 9, 10]
    row    = dict(
      prompt_ids=prompt, cot_ids=pat + [6, 7, 8, 9, 10], output_ids=[11],
    )
    item   = copygen_labels(row, max_cands=8, min_copy=5)
    self.assertEqual(
      item["h_idx"], list(range(len(prompt) - 1, len(prompt) + 10)),
    )
    self.assertEqual(item["matched"][:6], [0, 1, 2, 3, 4, 5])
    self.assertEqual(item["best_lens"][5], 5)
    self.assertEqual(item["first_lens"][5], 5)
    empty = dict(prompt_ids=[1], cot_ids=[], output_ids=[])
    self.assertIsNone(copygen_labels(empty, 8, 5))

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
