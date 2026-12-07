import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer import LLM, Params
from evo_infer.dspark import DSparkConfig, DSparkModel
from evo_infer.engine.drafter import _reserve
from evo_infer.engine.engine import LLMEngine
from evo_infer.l_locator import build_l_locator
from evo_infer.model.qwen import QwenForCausalLM
from evo_infer.params import COPY_MODES, Model, Spec
from evo_infer.r_locator import build_r_locator

LAYERS = (0, 1, 2, 3)

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, linear_num_kernel=4,
    linear_num_kq_heads=2, linear_num_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_hidden_layers=4,
  )

class Tokenizer:
  def encode(self, text, *, add_special_tokens):
    return [ord(char) - 32 for char in text]

  def decode(self, ids, *, skip_special_tokens):
    return "".join(chr(i + 32) for i in ids)

class LLMTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(23)
    self.model_cfg = model_cfg()
    self.model = QwenForCausalLM(self.model_cfg).eval()
    self.l_locator = build_l_locator(d_model=32, d=16).eval()
    self.r_locator = build_r_locator(d_model=32, d=16).eval()
    self.l_locator.hidden_layers = LAYERS
    self.r_locator.hidden_layers = LAYERS
    self.dspark_model = DSparkModel(DSparkConfig(
      block_size=4, hidden_size=32, draft_dim=16, num_heads=4, markov_rank=8,
      vocab_size=64, hidden_layers=LAYERS,
    )).eval()

  def params(self, max_gen_tokens=16384):
    params = Params(model=self.model_cfg)
    params.runtime.device = torch.device("cpu")
    params.runtime.max_gen_tokens = max_gen_tokens
    params.cache.block_size = 4
    return params

  def llm(self, copy=None, dspark=None, params=None):
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=16),
      patch(
        "evo_infer.engine.engine.build_l_locator",
        return_value=self.l_locator,
      ),
      patch(
        "evo_infer.engine.engine.build_r_locator",
        return_value=self.r_locator,
      ),
      patch("evo_infer.llm._load_tokenizer", return_value=Tokenizer()),
      patch(
        "evo_infer.llm.QwenForCausalLM.from_pretrained",
        return_value=self.model,
      ),
    ):
      return LLM(
        "dummy", copy=copy, dspark=dspark, params=params or self.params(),
      )

  def drafter_pairs(self):
    pairs = (
      ("ar", None, None),
      ("locator", "copy_locator", None),
      ("copygen", "copygen", None),
      ("ngram", "ngram", None),
      ("dspark", None, self.dspark_model),
      ("locator+dspark", "copy_locator", self.dspark_model),
      ("copygen+dspark", "copygen", self.dspark_model),
      ("ngram+dspark", "ngram", self.dspark_model),
    )
    return pairs

  def test_single_and_batch(self):
    llm = self.llm(params=self.params(max_gen_tokens=3))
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
        self.assertEqual(engine.copy_mode, copy)
        self.assertEqual(engine.copy_drafter is not None, copy is not None)
        self.assertEqual(
          engine.dspark_drafter is not None, dspark is not None,
        )

  def test_invalid_copy_mode_is_rejected(self):
    with self.assertRaises(AssertionError):
      self.llm(copy="missing")

  def test_spec_controls_copy_mode_and_defaults(self):
    self.assertEqual(
      COPY_MODES, (None, "copygen", "copy_locator", "ngram"),
    )
    spec = Spec()
    self.assertIsNone(spec.copy)
    self.assertFalse(spec.dspark)
    self.assertEqual(spec.l_backend, "attn")
    self.assertEqual(spec.r_backend, "two_stage")
    self.assertEqual(spec.locator_dim, 512)
    self.assertEqual(spec.min_copy, 5)
    self.assertEqual(spec.ngram_size, 4)
    self.assertEqual(spec.ngram_draft, 16)
    params = self.params(max_gen_tokens=3)
    params.spec.copy = "ngram"
    engine = self.llm(params=params).engine
    self.assertEqual(engine.copy_mode, "ngram")

  def test_drafts_match_ar(self):
    prompts = ["ABCABC", "DE", "FGH"]
    for max_gen_tokens in (0, 8):
      params = self.params(max_gen_tokens)
      ar = self.llm(params=params)
      variants = [
        (name, self.llm(copy, dspark, params))
        for name, copy, dspark in self.drafter_pairs()
      ]
      expected = ar.generate(prompts)
      lengths = [len(text) for text in expected]
      self.assertEqual(lengths, [max_gen_tokens] * len(prompts))
      for name, llm in variants:
        with self.subTest(variant=name, max_gen_tokens=max_gen_tokens):
          self.assertEqual(llm.generate(prompts), expected)
          self.assertEqual(llm.generate(prompts[:1]), expected[:1])

  def fake_propose(self, drafts):
    def propose(seqs, budget, block_manager):
      extras = {}
      for seq in seqs:
        extra = drafts.get(seq.seq_id, ())
        reserved, budget = _reserve(
          seq, list(extra), budget, block_manager,
        )
        if reserved:
          extras[seq.seq_id] = reserved
      return extras, budget

    return propose

  def run_copy_rollback(self, copy, dspark=None):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm()
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    engine = self.llm(copy, dspark).engine
    seqs = [engine.add_request(ids[i], count) for i in range(len(ids))]
    engine.step()
    running = list(engine.scheduler.running)
    self.assertEqual(len(running), len(seqs))
    wants = [expected[seqs.index(seq)] for seq in running]
    self.assertEqual(
      [seq.token_ids[-1] for seq in running], [want[0] for want in wants],
    )
    drafts = {}
    for i, (seq, want) in enumerate(zip(running, wants)):
      draft = want[1:5]
      if i == 1:
        draft = list(draft)
        draft[1] = (draft[1] + 1) % 64
      drafts[seq.seq_id] = draft
    with (
      patch.object(engine.cache, "restore_gdn",
                   wraps=engine.cache.restore_gdn) as restore,
      patch.object(engine.copy_drafter, "propose",
                   side_effect=self.fake_propose(drafts)),
    ):
      engine.step()
      restore.assert_called_once()
      self.assertEqual(restore.call_args.args[0], [running[1].gdn_id])
    while not engine.scheduler.is_finished():
      engine.step()
    for seq, want in zip(seqs, expected):
      self.assertEqual(seq.gen_token_ids, want)
    self.assert_states_released(engine)

  def assert_states_released(self, engine):
    drafter = engine.copy_drafter
    if hasattr(drafter, "states"):
      self.assertFalse(drafter.states)
    if hasattr(drafter, "l_states"):
      self.assertFalse(drafter.l_states)
      self.assertFalse(drafter.r_states)
    if engine.dspark_drafter is not None:
      self.assertFalse(engine.dspark_drafter.anchor_hiddens)

  def test_multi_sequence_copy_rollback(self):
    for copy in ("copygen", "copy_locator", "ngram"):
      with self.subTest(copy=copy):
        self.run_copy_rollback(copy)

  def test_copy_plus_dspark_cascade_and_rollback(self):
    for copy in ("copygen", "copy_locator", "ngram"):
      with self.subTest(copy=copy):
        self.run_cascade(copy)

  def run_cascade(self, copy):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm()
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    engine = self.llm(copy, self.dspark_model).engine
    seqs = [engine.add_request(ids[i], count) for i in range(len(ids))]
    engine.step()
    running = list(engine.scheduler.running)
    wants = [expected[seqs.index(seq)] for seq in running]
    last = [seq.token_ids[-1] for seq in running]
    self.assertEqual(last, [want[0] for want in wants])
    copy_draft = list(wants[0][1:5])
    copy_draft[1] = (copy_draft[1] + 1) % 64
    copy_drafts = {running[0].seq_id: copy_draft}
    ds_drafts = [want[1:5] for want in wants[1:]]
    confidence = torch.ones(2, 4)
    with ExitStack() as stack:
      restore = stack.enter_context(patch.object(
        engine.cache, "restore_gdn", wraps=engine.cache.restore_gdn,
      ))
      draft = stack.enter_context(patch.object(
        self.dspark_model, "draft",
        return_value=(ds_drafts, confidence),
      ))
      stack.enter_context(patch.object(
        engine.copy_drafter, "propose",
        side_effect=self.fake_propose(copy_drafts),
      ))
      engine.step()
    draft.assert_called_once()
    self.assertEqual(draft.call_args.args[1].tolist(), last[1:])
    restore.assert_called_once()
    self.assertEqual(restore.call_args.args[0], [running[0].gdn_id])
    while not engine.scheduler.is_finished():
      engine.step()
    for seq, want in zip(seqs, expected):
      self.assertEqual(seq.gen_token_ids, want)
    self.assert_states_released(engine)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
