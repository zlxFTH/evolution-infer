import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
  from infer import Cache, DecodeStats, LLM, SamplingParams, generate_with_copy

from pld import generate_pld
from sam_decoding import SuffixAutomaton, generate_sam

class SuffixAutomatonTest(unittest.TestCase):
  def test_online_match_excludes_new_token(self):
    sam = SuffixAutomaton()
    for tok, length, end in (
      (1, 0, 0), (2, 0, 0), (3, 0, 0), (2, 1, 2), (3, 2, 3),
      (2, 3, 4), (3, 4, 5), (4, 0, 0), (2, 1, 2), (3, 2, 3), (4, 3, 8),
    ):
      sam.step_and_extend(tok)
      self.assertEqual((sam.match_len, sam.endpos), (length, end))

  def test_longest_suffix_with_preindexed_prompt(self):
    sam = SuffixAutomaton()
    for tok in (1, 2, 3, 1, 2, 4):
      sam.extend(tok)
    for tok, length, end in (
      (1, 1, 1), (2, 2, 2), (4, 3, 6), (1, 4, 7), (2, 5, 8),
      (3, 3, 3), (5, 0, 0), (5, 1, 13),
    ):
      sam.step_and_extend(tok)
      self.assertEqual((sam.match_len, sam.endpos), (length, end))

class DecodeTest(unittest.TestCase):
  def test_pld_prefers_longest_suffix_with_matching_continuation(self):
    history = [2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 3, 7, 1, 2, 3]
    with patch("pld.decoder.generate_with_copy") as generate:
      generate_pld(None, None, history, 3, max_ngram=3, draft_len=2)
    propose = generate.call_args.kwargs["propose"]
    self.assertEqual(propose(history, None, 4, 3), [4, 5])
    self.assertEqual(propose(history, None, 4, 1), [4])
    self.assertEqual(propose(history, None, 7, 3), [7, 1])
    self.assertEqual(propose(history, None, 3, 3), [])

  @torch.no_grad()
  def test_lossless_decode_on_repetitive_prompt(self):
    torch.manual_seed(23)
    model = LLM().bfloat16().eval()
    # Favor repeats without collapsing the stochastic distribution.
    model.lm_head.weight.copy_(model.model.embed_tokens.weight * 0.12)
    prompt, count = torch.tensor([7] * 8), 20
    cache = Cache(len(prompt) + count, device="cpu")
    for temperature, top_k, top_p in ((0.0, 0, 1.0), (0.8, 12, 0.95)):
      def params():
        return SamplingParams(
          temperature, top_k, top_p, torch.Generator().manual_seed(1234),
        )

      reference = params()
      expected = generate_with_copy(
        model, cache, prompt, count, sampling=reference,
      )
      for decode in (generate_pld, generate_sam):
        with self.subTest(decoder=decode.__name__, temperature=temperature):
          stats, sampling = DecodeStats(), params()
          actual = decode(
            model, cache, prompt, count, sampling=sampling, stats=stats,
          )
          self.assertEqual(actual, expected)
          self.assertEqual(cache.seq_len, len(prompt) + count)
          self.assertTrue(torch.equal(
            sampling.generator.get_state(), reference.generator.get_state(),
          ))
          self.assertGreater(stats.proposals, 0)
          self.assertGreater(stats.accepted_tokens, 0)
          if temperature == 0.0:
            self.assertGreater(stats.accepted_tokens, stats.proposals)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
