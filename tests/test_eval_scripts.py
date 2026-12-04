import io
import json
import random
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copy_locator import BLOCK_SIZE, HIDDEN_LAYERS, create_locator
from evo_infer.copy_locator.cache import token_ids
from evo_infer.copy_locator.train import sample_anchors
from scripts import bench_all
from scripts.bench_all import extract_eval_prompt, sample_rows
from scripts.eval_common import DOMAINS, MAX_TOKENS
from scripts.eval_locator import evaluate_locator

def turn(prompt, cot=(), output=(), **copies):
  return dict(
    prompt_ids=prompt, cot_ids=list(cot), output_ids=list(output), **copies,
  )

class EvaluateLocatorTest(unittest.TestCase):
  def test_metrics_and_micro_average_across_single_and_multi_turns(self):
    b = BLOCK_SIZE
    prompt = list(range(1, b + 9))
    copied = prompt[b : b + 5]
    p = len(prompt)
    single = dict(
      turn(
        prompt, output=copied + prompt[:5] + [101],
        copy_output=[[0, b, b + 5]],
      ),
      domain="code", anchors=[(p + 10, -1, -1), (p, b, b + 5), (p + 5, -1, -1)],
    )
    multi = {
      "domain": "claude", "anchors": [(10, 0, 5)],
      "turns": [
        turn([5, 6, 7, 8, 9, 10], [11], [12]),
        turn([13, 14], [5, 6, 7, 8, 9], [98], copy_cot=[[0, 0, 5]]),
      ],
    }
    locator = create_locator("v1", d_model=8, d=8)
    original_session = locator.new_session
    seed = random.Random(17)

    def sample(row, rng, count, min_copy):
      self.assertEqual(rng.random(), seed.random())
      self.assertEqual(count, 32)
      tokens, segments, _ = sample_anchors(row, seed, count, min_copy)
      sample_anchors(row, rng, count, min_copy)
      return tokens, segments, row["anchors"]

    def new_session(ids, max_new_tokens):
      session = original_session(ids, max_new_tokens)

      def propose(history, hidden, next_id, budget):
        self.assertEqual(len(history), session.visible)
        return {p: copied, p + 5: prompt[1:6]}.get(len(history), [])

      session.propose = propose
      if ids != prompt:
        session.start_positions = lambda _: ()
      return session

    def loss_fn(model, x, tokens, prompt_len, anchors):
      self.assertEqual(prompt_len, p if len(anchors) == 3 else 6)
      self.assertEqual(len(x), max(t for t, _, _ in anchors))
      start = 2 if prompt_len == p else 6
      return {
        "start_block": x.new_tensor(start * len(anchors)),
        "end_tok": x.new_tensor(1.0),
      }

    def predict_end(x, visible, left, *features):
      return left + 5 + (left == 0)

    def start_blocks(x, visible):
      # Class 2 is block 1; class 0 is NO_COPY, not block 0.
      return x.new_tensor([[0, 1, 2]] if len(x) > b else [[2, 1, 0]])

    with (
      TemporaryDirectory() as tmp,
      patch("evo_infer.copy_locator.train.sample_anchors", side_effect=sample),
      patch.object(locator, "new_session", side_effect=new_session),
      patch.object(locator, "predict_end", side_effect=predict_end),
      patch.object(locator, "start_blocks", side_effect=start_blocks),
    ):
      validation = []
      for row in (single, multi):
        path = Path(tmp) / f"{row['domain']}.pt"
        h = torch.zeros(1, len(token_ids(row)) - 1, 8)
        torch.save(tuple(h for _ in HIDDEN_LAYERS), path)
        validation.append((row, path))
      result = evaluate_locator(locator, validation, "v1", loss_fn=loss_fn)

    self.assertEqual(set(result), {*DOMAINS, "overall"})
    self.assertEqual(result["code"], {
      "test_loss": 3.0, "recall": 1.0, "prefix_match": 0.5, "fp_rate": 0.5,
      "oracle_l_end_exact": 1.0, "end_long": 0.0, "start_block_hit": 1.0,
    })
    self.assertEqual(result["claude"], {
      "test_loss": 7.0, "recall": 0.0, "prefix_match": None, "fp_rate": None,
      "oracle_l_end_exact": 0.0, "end_long": 1.0, "start_block_hit": 0.0,
    })
    self.assertEqual(result["overall"], {
      "test_loss": 4.0, "recall": 0.5, "prefix_match": 0.5, "fp_rate": 0.5,
      "oracle_l_end_exact": 0.5, "end_long": 0.5, "start_block_hit": 0.5,
    })
    self.assertTrue(all(v is None for v in result["wildchat"].values()))

  def test_start_block_hit_is_v1_only(self):
    locator = create_locator("v2", d_model=8, d=8)
    result = evaluate_locator(locator, [], "v2")
    self.assertNotIn("start_block_hit", result["overall"])
    self.assertIsNone(result["overall"]["test_loss"])

class BenchPromptTest(unittest.TestCase):
  def test_single_turn_uses_original_prompt(self):
    row = turn([1, 2], [3], [4])
    self.assertIs(extract_eval_prompt(row), row["prompt_ids"])

  def test_last_copy_turn_includes_history_but_not_target(self):
    first = turn([1], [2], [3], copy_output=[[0, 0, 5]])
    second = turn([4], [5], [6])
    third = turn([7, 8], [9], [10], copy_cot=[[0, 0, 5]])
    last = turn([11], [12], [13])
    row = {"turns": [first, second, third, last]}
    self.assertEqual(extract_eval_prompt(row), list(range(1, 9)))
    self.assertEqual(third["prompt_ids"], [7, 8])

  def test_prefix_cap_and_no_eligible_turn(self):
    marked = turn([7] * MAX_TOKENS, output=[8], copy_output=[[0, 0, 5]])
    self.assertEqual(extract_eval_prompt({"turns": [marked]}), [7] * MAX_TOKENS)
    later = turn([9], copy_cot=[[0, 0, 5]])
    row = {"turns": [marked, later]}
    self.assertEqual(extract_eval_prompt(row), [7] * MAX_TOKENS)
    self.assertIsNone(extract_eval_prompt({"turns": [turn([1]), marked]}))
    self.assertIsNone(extract_eval_prompt({"turns": [turn([1])]}))
    self.assertIsNone(extract_eval_prompt({"turns": []}))

  def test_sampling_is_stratified_and_excludes_ineligible_rows(self):
    rows = [dict(turn([i]), id=str(i), domain="code") for i in range(8)]
    rows += [
      {"id": "no-copy", "domain": "codex", "turns": [turn([1])]},
      {"id": "copy", "domain": "codex", "turns": [
        turn([1, 2, 3, 4, 5], output=range(1, 6), copy_output=[[0, 0, 5]]),
      ]},
    ]
    samples = sample_rows(iter(rows), per_domain=4, seed=42)
    self.assertEqual(samples, sample_rows(iter(rows), per_domain=4, seed=42))
    self.assertEqual(
      [domain for _, domain, _ in samples], ["code"] * 4 + ["codex"],
    )
    self.assertEqual(samples[-1], ("copy", "codex", [1, 2, 3, 4, 5]))

class BenchmarkTest(unittest.TestCase):
  def test_seven_modes_share_prompt_and_ar_reference(self):
    cot, answer = [11, 12, 13, 14, 15, 5, 6], [21, 22, 23, 24, 25]
    samples = [
      ("chat", "claude", cot + answer + [7, 2]), ("plain", "code", [1]),
    ]
    versions = ("v0", "v1", "v2", "v3_128", "v3_256")
    locators = {v: Path(f"{v}.pt") for v in versions}
    args = SimpleNamespace(copygen=Path("cg.pt"), max_new_tokens=16)
    tokenizer = Mock()
    tokenizer.encode.side_effect = [[2], [5, 6]]
    loads = Mock(side_effect=lambda plugin, path: plugin)
    model, cache = object(), object()

    def generate(m, c, plugin, prompt, budget, **kwargs):
      self.assertIs(m, model)
      self.assertIs(c, cache)
      self.assertEqual(budget, 16)
      stats = kwargs["stats"]
      stats.prefill_seconds = 1.0
      if prompt is samples[1][2]:
        self.assertEqual(kwargs["cot_end_ids"], ())
        return [8, 7]
      self.assertIs(prompt, samples[0][2])
      self.assertEqual(kwargs["cot_end_ids"], [5, 6])
      if plugin is not None:
        stats.proposals = 4
        stats.drafted_tokens = 18
        stats.accepted_tokens = 9
        stats.zero_accept_proposals = 1
      stats.rollbacks = int(plugin == "v2")
      return cot + (answer[:-1] + [99] if plugin == "v2" else answer) + [7]

    with (
      patch.multiple(
        bench_all, CopyGenHeads=lambda: "copygen", create_locator=lambda v: v,
        load_plugin=loads, generate_copygen=generate,
        generate_copy_locator=generate,
      ),
      patch.object(bench_all.torch.cuda, "synchronize"),
      patch.object(bench_all, "perf_counter", side_effect=[0, 3, 0, 2] * 7),
      redirect_stdout(io.StringIO()) as log,
    ):
      out = io.StringIO()
      bench_all.benchmark(
        model, cache, tokenizer, samples, locators, args, [0, 7], out,
      )
    rows = [json.loads(line) for line in out.getvalue().splitlines()]
    self.assertEqual(
      [row["mode"] for row in rows],
      [mode for mode in ("ar", "copygen", *versions) for _ in samples],
    )
    for chat, plain in zip(rows[::2], rows[1::2]):
      ar, v2 = chat["mode"] == "ar", chat["mode"] == "v2"
      with self.subTest(mode=chat["mode"]):
        dp_tokens, dp_spans = (7, 1) if v2 else (12, 2)
        self.assertEqual(chat["dp_copy_tokens"], dp_tokens)
        self.assertEqual(chat["dp_copy_spans"], dp_spans)
        self.assertEqual(chat["Cov"], 0.0 if ar else 18 / dp_tokens)
        self.assertEqual(chat["Acc"], 0.0 if ar else 0.5)
        self.assertEqual(chat["FP0"], 0.0 if ar else 0.25)
        self.assertEqual(chat["Frag"], 0.0 if ar else 4 / dp_spans)
        self.assertEqual(chat["TPS"], 6.5)
        self.assertEqual(chat["pure_decode_tok_s"], chat["TPS"])
        self.assertEqual(chat["Time"], 3.0)
        self.assertEqual(chat["EM vs AR"], not v2)
        self.assertEqual(chat["same_as_ar"], chat["EM vs AR"])
        self.assertEqual(chat["rollbacks"], int(v2))
        for key in (
          "dp_copy_tokens", "dp_copy_spans", "Cov", "Acc", "FP0", "Frag",
        ):
          self.assertEqual(plain[key], 0, key)
        self.assertEqual(plain["TPS"], 2.0)
        self.assertEqual(plain["Time"], 2.0)
        self.assertTrue(plain["EM vs AR"])
    self.assertEqual(
      [call.args[1] for call in loads.call_args_list],
      [args.copygen, *locators.values()],
    )
    header, *summary = log.getvalue().splitlines()[-8:]
    self.assertEqual(
      header.split()[-9:], "Cov Acc FP0 Frag TPS Time EM vs AR".split(),
    )
    fields = [line.split() for line in summary]
    by_mode = {cols[0]: cols[-7:] for cols in fields}
    self.assertEqual(
      by_mode["copygen"],
      ["1.500", "0.500", "0.250", "2.000", "5.00", "5.00", "2/2"],
    )
    self.assertEqual(by_mode["v2"][-1], "1/2")

if __name__ == "__main__":
  unittest.main(verbosity=2)
