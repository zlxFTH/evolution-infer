import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copygen import CopyGenHeads
from evo_infer.l_locator import LLocator
from evo_infer.params import (
  CopyGen as CGParams, LLocator as LParams, Model, Params, Spec,
)
from evo_infer.r_locator import RLocator
from evo_infer.utils.index import build_candidates
from scripts.train_l_locator import eval_split as eval_l
from scripts.train_r_locator import eval_split as eval_r
from train.copygen.eval import record_rollout
from train.copygen.train import CopyGenDataset, copygen_labels, copygen_loss
from train.dspark.data import training_example
from train.l_locator import train as train_l
from train.r_locator import train as train_r
from train.utils.data import conversation_spans, token_ids
from train.utils.locator import LocatorDataset

SELECTED_HIDDEN_LAYERS = Model().selected_hidden_layers
L_MIN_COPY = Spec().min_copy

DIMS = {"d_model": 8, "d": 8}

LOCATOR_ROW = {"turns": [
  dict(
    prompt_ids=list(range(1, 14)), cot_ids=list(range(1, 12)) + [91],
    output_ids=[92], copy_cot=[[0, 0, 11]], copy_output=[],
  ),
  dict(
    prompt_ids=list(range(30, 38)), cot_ids=list(range(1, 6)),
    output_ids=list(range(30, 35)) + [93], copy_cot=[[0, 13, 18]],
    copy_output=[[0, 26, 31]],
  ),
]}

class MultiTurnDataTest(unittest.TestCase):
  def test_reply_boundaries(self):
    row = {"turns": [
      dict(prompt_ids=[0, 1, 2, 3, 4, 5], cot_ids=[], output_ids=[]),
      dict(
        prompt_ids=[6], cot_ids=[7], output_ids=[8, 1, 2, 3, 4, 5],
        copy_output=[[1, 1, 6]],
      ),
      dict(prompt_ids=[9, 10], cot_ids=[], output_ids=[11, 12]),
    ]}
    _, spans, copies = conversation_spans(row)
    self.assertEqual(spans, [(7, 14), (16, 18)])
    self.assertEqual(copies, [(9, 1, 6, 14)])
    _, anchors, _ = training_example(row, 4)
    self.assertEqual(anchors, [6, 7, 8, 9])
    item = copygen_labels(row, 8, 5)
    self.assertEqual(item["h_idx"], [6, 7, 8, 9, 10, 11, 12, 15, 16])
    self.assertEqual(item["rem_lens"], [7, 6, 5, 4, 3, 2, 1, 2, 1])

class MultiTurnLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(42)
    self.tokens, self.labels = train_l.l_labels(
      LOCATOR_ROW, random.Random(17), 5,
    )
    self.hidden = tuple(
      torch.randn(len(self.tokens) - 1, DIMS["d_model"])
      for _ in SELECTED_HIDDEN_LAYERS
    )
    _, self.r_labels = train_r.r_labels(LOCATOR_ROW, 5)
    self.num_pos = len(self.r_labels)

  def test_tokens_and_label_offsets(self):
    first, second = LOCATOR_ROW["turns"]
    prefix = first["prompt_ids"] + first["cot_ids"] + first["output_ids"]
    suffix = second["prompt_ids"] + second["cot_ids"] + second["output_ids"]
    self.assertEqual(token_ids(first), prefix)
    self.assertEqual(token_ids(LOCATOR_ROW), prefix + suffix)
    tokens, spans, copies = conversation_spans(LOCATOR_ROW)
    self.assertEqual(tokens, prefix + suffix)
    self.assertEqual(spans, [(13, 26), (34, 45)])
    self.assertEqual(copies, [
      (13, 0, 11, 26), (34, 13, 18, 45), (39, 26, 31, 45),
    ])
    self.assertEqual(self.tokens, tokens)
    self.assertEqual(train_l.prompt_length(LOCATOR_ROW), 13)
    pos_set = {(t, e) for t, e, tag in self.labels if tag}
    neg_set = {(t, e) for t, e, tag in self.labels if not tag}
    self.assertEqual(pos_set, {(13, 26), (18, 26), (34, 45), (39, 45)})
    expected_neg = (
      {(t, 26) for t in range(20, 24)}
      | {(t, 45) for t in range(35, 39)}
      | {(t, 45) for t in range(40, 44)}
    )
    self.assertEqual(neg_set, expected_neg)
    self.assertEqual(self.r_labels, [
      (13, 0, 11), (18, 5, 11), (34, 13, 18), (39, 26, 31),
    ])

  def _make_l(self):
    return LLocator(Params(
      model=Model(hidden_size=8),
      spec=Spec(locator_dim=8, min_copy=L_MIN_COPY),
      l_locator=LParams(num_heads=4),
    ))

  def test_l_loss_is_finite_and_backpropagates(self):
    locator = self._make_l()
    cands = build_candidates(
      self.tokens, train_l.prompt_length(LOCATOR_ROW), self.labels,
      L_MIN_COPY, locator.params.l_locator.right_window,
    )
    x = locator.encode_src(self.hidden)
    idx = [t - 1 for t, _, _ in self.labels]
    q = locator.encode_query([h[idx] for h in self.hidden])
    losses = locator.loss(x, self.labels, q, cands)
    self.assertCountEqual(losses, ("pos", "neg", "rank"))
    for value in losses.values():
      self.assertTrue(value.isfinite())
    sum(losses.values()).backward()
    for name, param in locator.named_parameters():
      self.assertIsNotNone(param.grad, name)
      self.assertTrue(param.grad.isfinite().all(), name)
    key = ("src_encoder.projs.", "query_encoder.projs.")
    for name, param in locator.named_parameters():
      if name.startswith(key):
        self.assertGreater(param.grad.abs().sum().item(), 0., name)
    grad = locator.src_encoder.out_norm.weight.grad
    self.assertIsNotNone(grad)
    self.assertGreater(grad.abs().sum().item(), 0.)

  def _make_r(self):
    return RLocator(Params(
      model=Model(hidden_size=8), spec=Spec(locator_dim=8, min_copy=L_MIN_COPY),
    ))

  def test_r_loss_is_finite_and_backpropagates(self):
    locator = self._make_r()
    x = locator.encode_src(self.hidden)
    pos = self.r_labels
    q = locator.encode_query(
      [h[[t - 1 for t, _, _ in pos]] for h in self.hidden],
    )
    loss = locator.loss(x, pos, q)
    self.assertTrue(loss.isfinite())
    self.assertGreater(loss.item(), 0.)
    loss.backward()
    for name, param in locator.stop_head.named_parameters():
      if param.grad is not None:
        self.assertTrue(param.grad.isfinite().all(), name)
    stop_grad = locator.stop_head.gate.weight.grad
    self.assertIsNotNone(stop_grad)
    self.assertGreater(stop_grad.abs().sum().item(), 0.)

  def test_backward_matches_full_batch_for_both_targets(self):
    prompt_len = train_l.prompt_length(LOCATOR_ROW)
    n = len(self.labels)
    pos = self.r_labels
    cands = build_candidates(
      self.tokens, prompt_len, self.labels, 5, LParams().right_window,
    )
    for target in ("l", "r"):
      with self.subTest(target=target):
        locator = self._make_l() if target == "l" else self._make_r()
        split = deepcopy(locator)

        def run(model, batch_size):
          x = model.encode_src(self.hidden)
          rows = self.labels if target == "l" else pos
          q = model.encode_query(
            [h[[t - 1 for t, _, _ in rows]] for h in self.hidden],
          )
          if target == "l":
            return train_l.backward_l(
              model, x, q, self.labels, cands, n, batch_size,
            )
          return train_r.backward_r(
            model, x, pos, self.num_pos, batch_size, q=q,
          )

        full = run(locator, n)
        parts = run(split, 1)
        torch.testing.assert_close(dict(parts), dict(full))
        for a, b in zip(locator.parameters(), split.parameters()):
          torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)

  def test_dataset_filters_by_target(self):
    items = [(LOCATOR_ROW, self.hidden)]
    build_l = train_l.make_l_item(5, LParams().right_window)
    build_r = train_r.make_r_item(5)
    l_item = LocatorDataset(items, build_l, 7)[0]
    r_item = LocatorDataset(items, build_r, 7)[0]
    self.assertIsNotNone(l_item["candidates"])
    self.assertNotIn("candidates", r_item)
    self.assertEqual(len(l_item["labels"]), len(self.labels))
    self.assertEqual(len(r_item["labels"]), self.num_pos)
    self.assertTrue(all(l >= 0 for _, l, _ in r_item["labels"]))
    no_copy = {"turns": [dict(
      prompt_ids=list(range(1, 20)), cot_ids=list(range(1, 10)),
      output_ids=[], copy_cot=[], copy_output=[],
    )]}
    empty = LocatorDataset([(no_copy, self.hidden)], build_r, 7)
    self.assertIsNone(empty[0])

  def test_eval_split_for_both_targets(self):
    with TemporaryDirectory() as tmp:
      path = Path(tmp) / "hidden.pt"
      torch.save(self.hidden, path)
      items = [({**LOCATOR_ROW, "_domain": "code"}, path)]
      cases = (
        (eval_l(self._make_l(), items, 0.05, 1.0), len(self.labels), "tpr"),
        (eval_r(self._make_r(), items, 0.05), self.num_pos, "exact"),
      )
      for result, used, metric in cases:
        with self.subTest(metric=metric):
          summary = result["by_domain"]["Overall"]
          self.assertEqual(summary["n"], used)
          self.assertGreater(summary["loss"], 0.)
          self.assertLess(summary["loss"], float("inf"))
          self.assertIn(metric, summary)
          self.assertEqual(summary, result["by_domain"]["copygen/code"])

class MultiTurnCopyGenTest(unittest.TestCase):
  def setUp(self):
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    self.row = {"turns": [
      dict(prompt_ids=prompt, cot_ids=[11], output_ids=[12]),
      dict(
        prompt_ids=[20, 21],
        cot_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        output_ids=[13],
      ),
    ]}
    self.params = Params(
      model=Model(hidden_size=8),
      spec=Spec(min_copy=5),
      copygen=CGParams(min_match=5, max_candidates=8),
    )

  def test_labels_across_turns(self):
    item = copygen_labels(self.row, 8, 5)
    self.assertEqual(
      item["h_idx"], [9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
    )
    # Turn 2 resets after prompt [20, 21], then matches [1..10] from turn 1.
    self.assertEqual(item["matched"][:2], [0, 0])
    self.assertEqual(item["matched"][2:9], [0, 1, 2, 3, 4, 5, 6])
    self.assertEqual(item["best_lens"][7], 5)
    self.assertEqual(item["first_lens"][7], 5)
    self.assertIsNone(copygen_labels({"turns": []}, 8, 5))

  def test_copygen_dataset_and_loss(self):
    torch.manual_seed(42)
    heads  = CopyGenHeads(self.params, dropout=0.0)
    hidden = torch.randn(len(token_ids(self.row)) - 1, 8)
    ds     = CopyGenDataset([(self.row, hidden)], 8, 5)
    item   = ds[0]
    self.assertEqual(item["hidden"].shape, (len(item["h_idx"]), 8))

    trig, length = copygen_loss(heads, item["hidden"], item)
    m    = torch.tensor(item["matched"], dtype=torch.long)
    l    = torch.tensor(item["best_lens"], dtype=torch.long)
    copy = (m >= 5) & (l >= 5)
    feat = heads.features(item["hidden"], m)
    expected_trig = F.cross_entropy(heads.trigger_head(feat), copy.long())
    expected_len  = F.smooth_l1_loss(
      heads.log_length(feat[copy]).squeeze(-1), l[copy].float().log(), beta=1.0,
    )
    torch.testing.assert_close(trig, expected_trig)
    torch.testing.assert_close(length, expected_len)
    (trig + length).backward()
    self.assertGreater(heads.trigger_head[-1].weight.grad.norm().item(), 0.0)
    self.assertGreater(heads.length_head[-1].weight.grad.norm().item(), 0.0)

  def test_rollout_exact_and_undo_cost(self):
    from collections import Counter

    item = copygen_labels(self.row, 8, 5)
    n    = len(item["matched"])
    probs = [0.0] * n
    preds = [5] * n
    probs[7] = 0.9
    c = Counter()
    record_rollout(c, item, probs, preds, 0.5, 5, 5, 0.05)
    self.assertEqual(c["tokens"], n)
    self.assertEqual(c["proposes"], 1)
    self.assertEqual(c["accepted"], 5)
    self.assertEqual(c["replays"], 0)
    self.assertAlmostEqual(c["cost"], (n - 5) + 1.0 + 0.05 * 4)

    preds[7] = 7
    c2 = Counter()
    record_rollout(c2, item, probs, preds, 0.5, 5, 5, 0.05)
    self.assertEqual(c2["tokens"], n)
    self.assertEqual(c2["proposed"], 6)
    self.assertEqual(c2["replays"], 1)
    self.assertAlmostEqual(c2["cost"], (n - 5) + 1.0 + 0.05 * 5 + 1.0)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
