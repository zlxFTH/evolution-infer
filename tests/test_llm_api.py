import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer import LLM, Params, dspark
from evo_infer.engine.drafter import (
  ChainDrafter, MixDrafter, NGramDrafter, _reserve,
)
from evo_infer.engine.engine import LLMEngine
from evo_infer.l_locator import LLocator
from evo_infer.mix import Mix
from evo_infer.model.qwen import Qwen
from evo_infer.params import DSpark, Model, SPEC_MODES, Spec
from evo_infer.r_locator import RLocator

MIN_COPY = Spec().min_copy

LAYERS = (0, 1, 2, 3)

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, num_linear_kernel=4,
    num_linear_kq_heads=2, num_linear_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_layers=4,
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
    self.model = Qwen(self.params()).eval()
    loc_params = Params(
      model=self.model_cfg, spec=Spec(locator_dim=16, min_copy=MIN_COPY),
    )
    self.l_locator = LLocator(loc_params).eval()
    self.r_locator = RLocator(loc_params).eval()
    dspark_params = Params(
      model=self.model_cfg,
      cache=self.model.params.cache,
      spec=Spec(hidden_layers=LAYERS, locator_dim=16),
      dspark=DSpark(
        normal_size=4, mix_size=16, num_layers=2, num_heads=4,
        num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
      ),
    )
    self.dspark_model = dspark.Model(dspark_params).eval()
    self.mix_model = Mix(dspark_params).eval()

  def params(self, max_gen_tokens=16384):
    params = Params(model=self.model_cfg, spec=Spec(hidden_layers=LAYERS))
    params.runtime.device = torch.device("cpu")
    params.runtime.max_gen_tokens = max_gen_tokens
    params.cache.block_size = 4
    return params

  def llm(self, mode=None, params=None):
    if params is None:
      params = self.params()
    if mode is not None:
      params = Params(
        runtime=params.runtime, scheduler=params.scheduler,
        cache=params.cache, model=params.model,
        spec=Spec(mode=mode, hidden_layers=LAYERS),
      )
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=16),
      patch(
        "evo_infer.engine.drafter.LLocator",
        return_value=self.l_locator,
      ),
      patch(
        "evo_infer.engine.drafter.RLocator",
        return_value=self.r_locator,
      ),
      patch(
        "evo_infer.dspark.Model",
        return_value=self.dspark_model,
      ),
      patch("evo_infer.engine.drafter.Mix", return_value=self.mix_model),
      patch("evo_infer.llm._load_tokenizer", return_value=Tokenizer()),
      patch("evo_infer.llm.load_qwen", return_value=self.model),
    ):
      return LLM("dummy", params=params)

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
    for mode in SPEC_MODES:
      with self.subTest(mode=mode):
        engine = self.llm(mode).engine
        self.assertIsInstance(engine, LLMEngine)
        self.assertEqual(engine.drafter is None, mode == "none")
        self.assertEqual(isinstance(engine.drafter, MixDrafter), mode == "mix")
        self.assertEqual(isinstance(engine.drafter, ChainDrafter), "+" in mode)
        self.assertEqual(
          engine.need_selected, mode not in ("none", "ngram", "copygen"),
        )

  def test_invalid_modes_are_rejected(self):
    for bad in ("missing", "ngram+dspark", None, 123):
      with self.subTest(mode=bad), self.assertRaises(AssertionError):
        Spec(mode=bad)
      params = self.params()
      params.spec.mode = bad
      with self.subTest(mutated=bad), self.assertRaises(AssertionError):
        self.llm(params=params)

  def test_spec_controls_mode_and_defaults(self):
    self.assertEqual(SPEC_MODES, (
      "none", "dspark", "ngram", "copygen", "copy_locator",
      "copygen+dspark", "copy_locator+dspark", "mix",
    ))
    spec = Spec()
    self.assertEqual(spec.mode, "none")
    self.assertIsNone(spec.mix_ckpt)
    self.assertEqual(spec.locator_dim, 512)
    self.assertEqual(spec.min_copy, 5)
    self.assertEqual(spec.ngram_size, 4)
    self.assertEqual(spec.ngram_draft, 16)
    params = self.params(max_gen_tokens=3)
    params.spec.mode = "ngram"
    engine = self.llm(params=params).engine
    self.assertIsInstance(engine.drafter, NGramDrafter)

  def test_engine_uses_drafter_feature_requirement(self):
    with patch.object(NGramDrafter, "need_selected", True):
      self.assertTrue(self.llm("ngram").engine.need_selected)

  def test_drafts_match_ar(self):
    prompts = ["ABCABC", "DE", "FGH"]
    for max_gen_tokens in (0, 8):
      params = self.params(max_gen_tokens)
      ar = self.llm("none", params=params)
      variants = [
        (mode, self.llm(mode, params=params)) for mode in SPEC_MODES
      ]
      expected = ar.generate(prompts)
      lengths = [len(text) for text in expected]
      self.assertEqual(lengths, [max_gen_tokens] * len(prompts))
      for mode, llm in variants:
        with self.subTest(mode=mode, max_gen_tokens=max_gen_tokens):
          self.assertEqual(llm.generate(prompts), expected)
          self.assertEqual(llm.generate(prompts[:1]), expected[:1])

  def fake_propose(self, drafts):
    def propose(seqs, budget, block_manager, *_):
      extras = {}
      for seq in seqs:
        extra = drafts.get(seq.seq_id, ())
        reserved, budget = _reserve(
          seq, list(extra), budget, block_manager,
        )
        if reserved:
          extras[seq.seq_id] = reserved
      return extras, {}, budget

    return propose

  def assert_states_released(self, engine):
    def check(drafter):
      if isinstance(drafter, ChainDrafter):
        check(drafter.first)
        check(drafter.second)
        return
      if hasattr(drafter, "states"):
        self.assertFalse(drafter.states)

    if engine.drafter is not None:
      check(engine.drafter)

  def test_multi_sequence_copy_rollback(self):
    for mode in ("copygen", "copy_locator", "ngram"):
      with self.subTest(mode=mode):
        self.run_copy_rollback(mode)

  def run_copy_rollback(self, mode):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm("none")
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    engine = self.llm(mode).engine
    seqs = [engine.add_request(ids[i], count) for i in range(len(ids))]
    engine.step()
    running = list(engine.scheduler.running)
    wants = [expected[seqs.index(seq)] for seq in running]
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
      patch.object(engine.model.lm_head, "forward",
                   wraps=engine.model.lm_head.forward) as lm_head,
      patch.object(engine.drafter, "propose",
                   side_effect=self.fake_propose(drafts)),
    ):
      engine.step()
      restore.assert_called_once()
      lm_head.assert_called_once()
      self.assertEqual(restore.call_args.args[0], [running[1].gdn_id])
    while not engine.scheduler.is_finished():
      engine.step()
    for seq, want in zip(seqs, expected):
      self.assertEqual(seq.gen_token_ids, want)
    self.assert_states_released(engine)

  def test_serial_cascade_and_rollback(self):
    for mode in ("copygen+dspark", "copy_locator+dspark"):
      with self.subTest(mode=mode):
        self.run_cascade(mode)

  def run_cascade(self, mode):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm("none")
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    engine = self.llm(mode).engine
    seqs = [engine.add_request(ids[i], count) for i in range(len(ids))]
    engine.step()
    running = list(engine.scheduler.running)
    wants = [expected[seqs.index(seq)] for seq in running]
    last = [seq.token_ids[-1] for seq in running]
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
        return_value=(ds_drafts, confidence, None),
      ))
      stack.enter_context(patch.object(
        engine.drafter.first, "propose",
        side_effect=self.fake_propose(copy_drafts),
      ))
      engine.step()
    draft.assert_called_once()
    self.assertEqual(draft.call_args.args[3], last[1:])
    restore.assert_called_once()
    self.assertEqual(restore.call_args.args[0], [running[0].gdn_id])
    while not engine.scheduler.is_finished():
      engine.step()
    for seq, want in zip(seqs, expected):
      self.assertEqual(seq.gen_token_ids, want)
    self.assert_states_released(engine)

  def test_mix_rollback_and_state_release(self):
    prompts = ["ABCABCAB", "DE", "FGHIJKL"]
    count = 6
    ar = self.llm("none")
    ids = [ar.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected = ar.engine.generate(ids, count)
    engine = self.llm("mix").engine
    seqs = [engine.add_request(ids[i], count) for i in range(len(ids))]
    engine.step()
    running = list(engine.scheduler.running)
    wants = [expected[seqs.index(seq)] for seq in running]
    bad = list(wants[1][1:5])
    bad[1] = (bad[1] + 1) % 64
    drafts = {
      running[0].seq_id: wants[0][1:5],
      running[1].seq_id: bad,
    }
    with (
      patch.object(engine.cache, "restore_gdn",
                   wraps=engine.cache.restore_gdn) as restore,
      patch.object(engine.model.lm_head, "forward",
                   wraps=engine.model.lm_head.forward) as lm_head,
      patch.object(engine.drafter, "propose",
                   side_effect=self.fake_propose(drafts)),
    ):
      engine.step()
      restore.assert_called_once()
      lm_head.assert_called_once()
      self.assertEqual(restore.call_args.args[0], [running[1].gdn_id])
    while not engine.scheduler.is_finished():
      engine.step()
    for seq, want in zip(seqs, expected):
      self.assertEqual(seq.gen_token_ids, want)
    self.assert_states_released(engine)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
