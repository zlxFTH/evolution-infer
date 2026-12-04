import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import evo_infer.model.constant as constant

with patch.multiple(
  constant, hidden_size=32, intermediate_size=48, max_positions=128,
  rotary_dim=4, num_heads=4, num_kv_heads=2, head_dim=8,
  linear_num_kernel=4, linear_num_kq_heads=2,
  linear_num_v_heads=6, linear_head_dim=4,
  block=4, vocab_size=64, num_hidden_layers=4,
  qk_dim=8, v_dim=24, conv_dim=40,
  kv_shape=(2, 8), conv_shape=(40, 3), recur_shape=(6, 4, 4),
):
  from evo_infer import LLM, LLMEngine, QwenForCausalLM
  from evo_infer import params
  from evo_infer.copy_locator import create_locator
  from evo_infer.copygen import CopyGenHeads
  from evo_infer.dspark import DSparkConfig, DSparkModel

class Tokenizer:
  def encode(self, text, *, add_special_tokens):
    return [ord(char) - 32 for char in text]

  def decode(self, ids, *, skip_special_tokens):
    return "".join(chr(i + 32) for i in ids)

class LLMTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(23)
    self.model = QwenForCausalLM().eval()

  def llm(self, draft="ar", drafter=None):
    with (
      patch.object(params.runtime, "device", "cpu"),
      patch.object(params.cache, "block_size", 4),
      patch("evo_infer.engine.engine._auto_num_blocks",
            return_value=16),
      patch("evo_infer.llm._load_tokenizer", return_value=Tokenizer()),
      patch("evo_infer.llm.QwenForCausalLM", return_value=self.model),
      patch("evo_infer.llm.load_model"),
    ):
      return LLM("dummy", draft=draft, drafter=drafter)

  def drafters(self):
    dspark = DSparkModel(DSparkConfig(
      block_size=4, hidden_size=32, draft_dim=16, num_heads=4, markov_rank=8,
      vocab_size=64, hidden_layers=(0, 1, 2, 3),
    )).eval()
    return (
      ("ar", None),
      ("dspark", dspark),
      ("copy_locator", create_locator(d_model=32, d=16).eval()),
      ("copygen", CopyGenHeads(dim=32).eval()),
    )

  def test_single_and_batch(self):
    llm = self.llm()
    prompts = ["ABC", "DE"]
    with patch.object(params.runtime, "max_tokens", 3):
      batch = llm.generate(prompts)
      single = llm.generate(prompts[:1])
    self.assertIsInstance(batch, list)
    self.assertEqual(len(batch), 2)
    for text in batch:
      self.assertIsInstance(text, str)
      self.assertEqual(len(text), 3)
    self.assertEqual(single, batch[:1])

  def test_engines_are_batched(self):
    for draft, drafter in self.drafters():
      with self.subTest(draft=draft):
        self.assertIsInstance(self.llm(draft, drafter).engine, LLMEngine)

  def test_drafts_match_ar(self):
    prompts = ["ABCABC", "DE", "FGH"]
    ar = self.llm()
    drafts = [
      (draft, self.llm(draft, drafter))
      for draft, drafter in self.drafters() if drafter is not None
    ]
    layers = (0, 1, 2, 3)
    with (
      patch("evo_infer.copy_locator.decoder.HIDDEN_LAYERS", layers),
      patch("evo_infer.engine.copy_engine.HIDDEN_LAYERS", layers),
    ):
      for max_tokens in (0, 8):
        with patch.object(params.runtime, "max_tokens", max_tokens):
          expected = ar.generate(prompts)
          lengths = [len(text) for text in expected]
          self.assertEqual(lengths, [max_tokens] * len(prompts))
          for draft, llm in drafts:
            with self.subTest(draft=draft, max_tokens=max_tokens):
              self.assertEqual(llm.generate(prompts), expected)
              self.assertEqual(llm.generate(prompts[:1]), expected[:1])

  def test_multi_sequence_copy_rollback(self):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm()
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    layers = (0, 1, 2, 3)
    with (
      patch("evo_infer.copy_locator.decoder.HIDDEN_LAYERS", layers),
      patch("evo_infer.engine.copy_engine.HIDDEN_LAYERS", layers),
    ):
      for draft, drafter in self.drafters()[2:]:
        with self.subTest(draft=draft):
          engine = self.llm(draft, drafter).engine
          seqs = [engine.add_request(ids[i], count) for i in range(len(ids))]
          engine.step()
          running = list(engine.scheduler.running)
          self.assertEqual(len(running), len(seqs))
          drafts = []
          for seq in running:
            want = expected[seqs.index(seq)]
            self.assertEqual(seq.token_ids[-1], want[0])
            drafts.append([seq.token_ids[-1], *want[1:5]])
          corrupted = drafts[1]
          corrupted[2] = (corrupted[2] + 1) % 64
          with ExitStack() as stack:
            for seq, proposed in zip(running, drafts):
              stack.enter_context(patch.object(
                engine.states[seq.seq_id], "propose",
                return_value=proposed,
              ))
            restore = stack.enter_context(patch.object(
              engine.cache, "restore_gdn", wraps=engine.cache.restore_gdn,
            ))
            engine.step()
          restore.assert_called_once()
          self.assertEqual(restore.call_args.args[0], [running[1].gdn_slot])
          while not engine.scheduler.is_finished():
            engine.step()
          for seq, want in zip(seqs, expected):
            self.assertEqual(seq.completion_token_ids, want)
          self.assertFalse(engine.states)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
