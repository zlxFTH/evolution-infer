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
from evo_infer import LLM, Params
from evo_infer.copy_locator import create_locator
from evo_infer.copygen import CopyGenHeads
from evo_infer.dspark import DSparkConfig, DSparkModel
from evo_infer.engine.engine import LLMEngine
from evo_infer.model.qwen import QwenForCausalLM

DIMS = dict(
  hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
  num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
  linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
  vocab_size=64, num_hidden_layers=4, qk_dim=8, v_dim=24, conv_dim=40,
  kv_shape=(2, 8), conv_shape=(40, 3), recur_shape=(6, 4, 4),
)

class Tokenizer:
  def encode(self, text, *, add_special_tokens):
    return [ord(char) - 32 for char in text]

  def decode(self, ids, *, skip_special_tokens):
    return "".join(chr(i + 32) for i in ids)

class LLMTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    patcher = patch.multiple(constant, **DIMS)
    patcher.start()
    cls.addClassCleanup(patcher.stop)

  def setUp(self):
    torch.manual_seed(23)
    self.model = QwenForCausalLM().eval()

  def params(self, max_tokens=16384):
    params = Params()
    params.runtime.device = "cpu"
    params.runtime.max_tokens = max_tokens
    params.cache.block_size = 4
    return params

  def llm(self, copy=None, dspark=None, params=None):
    with (
      patch("evo_infer.engine.engine._auto_num_blocks",
            return_value=16),
      patch("evo_infer.llm._load_tokenizer", return_value=Tokenizer()),
      patch("evo_infer.llm.QwenForCausalLM.from_pretrained",
            return_value=self.model),
    ):
      return LLM(
        "dummy", copy=copy, dspark=dspark, params=params or self.params(),
      )

  def drafter_pairs(self):
    locator = create_locator(d_model=32, d=16).eval()
    copygen = CopyGenHeads(dim=32).eval()
    dspark = DSparkModel(DSparkConfig(
      block_size=4, hidden_size=32, draft_dim=16, num_heads=4, markov_rank=8,
      vocab_size=64, hidden_layers=(0, 1, 2, 3),
    )).eval()
    return (
      ("ar", None, None),
      ("locator", locator, None),
      ("copygen", copygen, None),
      ("dspark", None, dspark),
      ("locator+dspark", locator, dspark),
      ("copygen+dspark", copygen, dspark),
    )

  def test_single_and_batch(self):
    llm = self.llm(params=self.params(max_tokens=3))
    prompts = ["ABC", "DE"]
    batch = llm.generate(prompts)
    single = llm.generate(prompts[:1])
    self.assertIsInstance(batch, list)
    self.assertEqual(len(batch), 2)
    for text in batch:
      self.assertIsInstance(text, str)
      self.assertEqual(len(text), 3)
    self.assertEqual(single, batch[:1])

  def test_engines_are_batched(self):
    for name, copy, dspark in self.drafter_pairs():
      with self.subTest(variant=name):
        engine = self.llm(copy, dspark).engine
        self.assertIsInstance(engine, LLMEngine)
        self.assertEqual(engine.copy_drafter is not None, copy is not None)
        self.assertEqual(
          engine.dspark_drafter is not None, dspark is not None,
        )

  def test_drafts_match_ar(self):
    prompts = ["ABCABC", "DE", "FGH"]
    layers = (0, 1, 2, 3)
    with patch("evo_infer.copy_locator.HIDDEN_LAYERS", layers):
      for max_tokens in (0, 8):
        params = self.params(max_tokens)
        ar = self.llm(params=params)
        variants = [
          (name, self.llm(copy, dspark, params))
          for name, copy, dspark in self.drafter_pairs()
        ]
        expected = ar.generate(prompts)
        lengths = [len(text) for text in expected]
        self.assertEqual(lengths, [max_tokens] * len(prompts))
        for name, llm in variants:
          with self.subTest(variant=name, max_tokens=max_tokens):
            self.assertEqual(llm.generate(prompts), expected)
            self.assertEqual(llm.generate(prompts[:1]), expected[:1])

  def test_multi_sequence_copy_rollback(self):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm()
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    layers = (0, 1, 2, 3)
    with patch("evo_infer.copy_locator.HIDDEN_LAYERS", layers):
      for name, copy, dspark in self.drafter_pairs():
        if copy is None or dspark is not None:
          continue
        with self.subTest(variant=name):
          engine = self.llm(copy, dspark).engine
          seqs = [
            engine.add_request(ids[i], count) for i in range(len(ids))
          ]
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
                engine.copy_drafter.states[seq.seq_id], "propose",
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
          self.assertFalse(engine.copy_drafter.states)

  def test_copy_plus_dspark_cascade_and_rollback(self):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    layers = (0, 1, 2, 3)
    ar = self.llm()
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    with patch("evo_infer.copy_locator.HIDDEN_LAYERS", layers):
      for name, copy, dspark in self.drafter_pairs():
        if copy is None or dspark is None:
          continue
        with self.subTest(variant=name):
          engine = self.llm(copy, dspark).engine
          seqs = [
            engine.add_request(ids[i], count) for i in range(len(ids))
          ]
          engine.step()
          running = list(engine.scheduler.running)
          self.assertEqual(len(running), len(seqs))
          wants = [expected[seqs.index(seq)] for seq in running]
          last = [seq.token_ids[-1] for seq in running]
          self.assertEqual(last, [want[0] for want in wants])
          copy_draft = [last[0], *wants[0][1:5]]
          copy_draft[2] = (copy_draft[2] + 1) % 64
          copy_drafts = [copy_draft, [], []]
          ds_drafts = [want[1:5] for want in wants[1:]]
          confidence = torch.ones(2, 4)
          with ExitStack() as stack:
            restore = stack.enter_context(patch.object(
              engine.cache, "restore_gdn", wraps=engine.cache.restore_gdn,
            ))
            draft = stack.enter_context(patch.object(
              dspark, "draft", return_value=(ds_drafts, confidence),
            ))
            for seq, proposed in zip(running, copy_drafts):
              state = engine.copy_drafter.states[seq.seq_id]
              stack.enter_context(patch.object(
                state, "propose", return_value=proposed,
              ))
            engine.step()
          draft.assert_called_once()
          self.assertEqual(
            draft.call_args.args[1].tolist(), last[1:],
          )
          restore.assert_called_once()
          self.assertEqual(restore.call_args.args[0], [running[0].gdn_slot])
          while not engine.scheduler.is_finished():
            engine.step()
          for seq, want in zip(seqs, expected):
            self.assertEqual(seq.completion_token_ids, want)
          self.assertFalse(engine.copy_drafter.states)
          self.assertFalse(engine.dspark_drafter.anchor_hiddens)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
