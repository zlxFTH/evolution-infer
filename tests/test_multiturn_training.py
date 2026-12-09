import io
import random
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.l_locator import (
  COARSE_WINDOW, HIDDEN_LAYERS, LLocator, MIN_COPY as L_MIN_COPY, N_HEADS,
  RIGHT_WINDOW, TOP_M, l_loss,
)
from evo_infer.l_locator.training import candidate_batch_cpu
from evo_infer.r_locator import (
  EARLY_STOP_EPS, MAX_TRAIN_LEN, N_HEADS as R_HEADS, RLocator, SCAN_CHUNK,
  r_loss,
)
from train.l_locator import train as train_l
from train.locator_common import (
  positive_anchors, prompt_length, sample_anchors, token_ids,
)
from train.r_locator import train as train_r
from evo_infer.copygen import CopyGenHeads, MIN_COPY, MIN_MATCH
from evo_infer.params import Cache, Model, Params, Runtime, Scheduler, Spec
from train.copygen import train_loss, training_example, validate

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

class MultiTurnLocatorTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(42)
    self.tokens, self.anchors = sample_anchors(
      LOCATOR_ROW, random.Random(17), 32, 5,
    )
    self.hidden = tuple(
      torch.randn(len(self.tokens) - 1, DIMS["d_model"])
      for _ in HIDDEN_LAYERS
    )
    self.n_pos = len(positive_anchors(self.anchors))

  def test_tokens_and_anchor_offsets(self):
    first, second = LOCATOR_ROW["turns"]
    prefix = first["prompt_ids"] + first["cot_ids"] + first["output_ids"]
    suffix = second["prompt_ids"] + second["cot_ids"] + second["output_ids"]
    self.assertEqual(token_ids(first), prefix)
    self.assertEqual(token_ids(LOCATOR_ROW), prefix + suffix)
    self.assertEqual(self.tokens, prefix + suffix)
    self.assertEqual(prompt_length(LOCATOR_ROW), 13)
    expected = {(13 + i, i, 11) for i in range(7)}
    expected.update({
      (24, -1, -1), (25, -1, -1), (34, 13, 18), (39, 26, 31), (44, -1, -1),
    })
    self.assertEqual(len(self.anchors), len(expected))
    self.assertEqual(set(self.anchors), expected)
    self.assertEqual(self.n_pos, 9)

  def test_l_loss_is_finite_and_backpropagates(self):
    locator = LLocator(
      8, 8, L_MIN_COPY, COARSE_WINDOW, RIGHT_WINDOW, TOP_M, N_HEADS,
    )
    x = locator(self.hidden)
    idx = [t - 1 for t, _, _ in self.anchors]
    q = locator.encode_query([h[idx] for h in self.hidden])
    losses = l_loss(
      locator, x, self.tokens, prompt_length(LOCATOR_ROW), self.anchors,
      q, None,
    )
    self.assertCountEqual(losses, ("coarse", "start"))
    for value in losses.values():
      self.assertTrue(value.isfinite())
    sum(losses.values()).backward()
    for name, param in locator.named_parameters():
      self.assertIsNotNone(param.grad, name)
      self.assertTrue(param.grad.isfinite().all(), name)
    key = ("projs.", "query_encoder.projs.")
    for name, param in locator.named_parameters():
      if name.startswith(key):
        self.assertGreater(param.grad.abs().sum().item(), 0., name)
    grad = locator.out_norm.weight.grad
    self.assertIsNotNone(grad)
    self.assertGreater(grad.abs().sum().item(), 0.)

  def _make_r(self):
    return RLocator(
      8, 8, L_MIN_COPY, MAX_TRAIN_LEN, SCAN_CHUNK, EARLY_STOP_EPS, R_HEADS,
    )

  def test_r_loss_uses_positive_anchors_only(self):
    locator = self._make_r()
    x = locator(self.hidden)
    pos = positive_anchors(self.anchors)
    q = locator.encode_query(
      [h[[t - 1 for t, _, _ in pos]] for h in self.hidden],
    )
    losses = r_loss(locator, x, pos, q)
    self.assertCountEqual(losses, ("end",))
    for value in losses.values():
      self.assertTrue(value.isfinite())
      self.assertGreater(value.item(), 0.)
    neg_anchors = [(t, -1, -1) for t in (6, 18, 41)]
    neg_q = locator.encode_query(
      [h[[t - 1 for t, _, _ in neg_anchors]] for h in self.hidden],
    )
    negatives = r_loss(locator, x, neg_anchors, neg_q)
    for value in negatives.values():
      self.assertEqual(value.item(), 0.)
    sum(losses.values()).backward()
    for name, param in locator.stop_head.named_parameters():
      if param.grad is not None:
        self.assertTrue(param.grad.isfinite().all(), name)
    stop_grad = locator.stop_head.gate.weight.grad
    self.assertIsNotNone(stop_grad)
    self.assertGreater(stop_grad.abs().sum().item(), 0.)

  def test_backward_matches_full_batch_for_both_targets(self):
    prompt_len = prompt_length(LOCATOR_ROW)
    n = len(self.anchors)
    cands = candidate_batch_cpu(self.tokens, prompt_len, self.anchors, 5)
    for target in ("l", "r"):
      with self.subTest(target=target):
        locator = (
          LLocator(
            8, 8, L_MIN_COPY, COARSE_WINDOW, RIGHT_WINDOW, TOP_M, N_HEADS,
          )
          if target == "l"
          else self._make_r()
        )
        split = deepcopy(locator)

        def run(model, batch_size):
          x = model(self.hidden)
          if target == "l":
            return train_l.backward_l(
              model, x, None, self.tokens, prompt_len, self.anchors, cands,
              n, batch_size,
            )
          q = model.encode_query(
            [h[[t - 1 for t, _, _ in self.anchors]] for h in self.hidden],
          )
          return train_r.backward_r(
            model, x, self.anchors, self.n_pos, batch_size, q=q,
          )

        full = run(locator, n)
        parts = run(split, 1)
        torch.testing.assert_close(dict(parts), dict(full))
        for a, b in zip(locator.parameters(), split.parameters()):
          torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)

  def test_dataset_filters_by_target(self):
    items = [(LOCATOR_ROW, self.hidden)]
    l_item = train_l.LDataset(items, 5, 32, 7)[0]
    r_item = train_r.RDataset(items, 5, 32, 7)[0]
    self.assertIsNotNone(l_item["candidates"])
    self.assertIsNone(r_item["candidates"])
    self.assertEqual(len(l_item["anchors"]), len(self.anchors))
    self.assertEqual(len(r_item["anchors"]), self.n_pos)
    self.assertTrue(all(l >= 0 for _, l, _ in r_item["anchors"]))
    no_copy = {"turns": [dict(
      prompt_ids=list(range(1, 20)), cot_ids=list(range(1, 10)),
      output_ids=[], copy_cot=[], copy_output=[],
    )]}
    self.assertIsNone(train_r.RDataset([(no_copy, self.hidden)], 5, 32, 7)[0])

  def test_eval_and_validate_for_both_targets(self):
    with TemporaryDirectory() as tmp:
      path = Path(tmp) / "hidden.pt"
      torch.save(self.hidden, path)
      cases = (
        (
          lambda: LLocator(
            8, 8, L_MIN_COPY, COARSE_WINDOW, RIGHT_WINDOW, TOP_M, N_HEADS,
          ),
          train_l.eval_l, train_l.validate_l, len(self.anchors), "recall=",
        ),
        (
          self._make_r,
          train_r.eval_r, train_r.validate_r, self.n_pos, "end_exact=",
        ),
      )
      for make_loc, evaluate, validate_case, used, token in cases:
        with self.subTest(token=token):
          locator = make_loc()
          counts = evaluate(locator, [(LOCATOR_ROW, path)], 32)["data"]
          self.assertEqual(counts["anchors"], used)
          self.assertGreater(counts["loss"], 0.)
          with redirect_stdout(io.StringIO()) as log:
            value = validate_case(locator, [(LOCATOR_ROW, path)], 32)
          self.assertIsInstance(value, float)
          self.assertTrue(value < float("inf"))
          self.assertIn(token, log.getvalue())
          self.assertIn("val_loss=", log.getvalue())

class TinyBackbone(nn.Module):
  def __init__(self):
    super().__init__()
    self.embedding = nn.Embedding(10, 8)
    self.params = Params(
      runtime=Runtime(device="cpu"),
      scheduler=Scheduler(max_num_seqs=1),
      cache=Cache(block_size=4),
      model=Model(
        hidden_size=8, intermediate_size=8, num_heads=1, num_kv_heads=1,
        head_dim=8, rotary_dim=4, linear_num_kq_heads=1,
        linear_num_v_heads=1, linear_head_dim=4, block=4, vocab_size=10,
        num_hidden_layers=4,
      ),
      spec=Spec(hidden_layers=()),
    )

  def model(self, positions, ids, cache, batch_ctx):
    return self.embedding(ids), ()

class MultiTurnCopyGenTest(unittest.TestCase):
  def setUp(self):
    prompt = [1, 2, 3, 4, 5, 6]
    self.row = {"turns": [
      dict(prompt_ids=prompt, cot_ids=[7], output_ids=[8]),
      dict(prompt_ids=prompt, cot_ids=prompt + [7], output_ids=[9]),
    ]}
    self.example = training_example(self.row)

  def test_labels_and_reused_segment_boundaries(self):
    ids, p_len, matched, lengths, gen_mask = self.example
    self.assertEqual(ids, token_ids(self.row)[:-1])
    self.assertEqual(p_len, 6)
    self.assertEqual(gen_mask, [True, True] + [False] * 6 + [True] * 8)
    self.assertEqual(matched[:8], [0] * 8)
    self.assertEqual(lengths[:8], [0] * 8)
    # The next turn sees the repeated prompt as context, but its earlier
    # occurrence cannot be copied past its original segment boundary.
    self.assertEqual(matched[8:15], [6, 1, 2, 3, 4, 5, 6])
    self.assertEqual(lengths[8:15], [0, 5, 4, 3, 2, 1, 0])
    self.assertIsNone(training_example({"turns": []}))

  def test_loss_masks_prompt_and_out_of_range_targets(self):
    torch.manual_seed(42)
    backbone = TinyBackbone()
    heads = CopyGenHeads(8, 0.0)
    ids, p_len, matched, lengths, gen_mask = self.example
    matched, lengths = matched.copy(), lengths.copy()
    for i in range(2, 8):
      matched[i] = MIN_MATCH + 10
      lengths[i] = MIN_COPY + 10
    example = (
      ids, p_len, matched + [MIN_MATCH], lengths + [MIN_COPY],
      gen_mask + [True],
    )
    trig, length = train_loss(backbone, heads, example, device="cpu")
    hidden_idx = [5, 6, *range(13, len(ids))]
    label_idx = [i - p_len + 1 for i in hidden_idx]
    m = torch.tensor([matched[i] for i in label_idx])
    l = torch.tensor([lengths[i] for i in label_idx])
    copy = (m >= MIN_MATCH) & (l >= MIN_COPY)
    with torch.no_grad():
      hidden = backbone.embedding(torch.tensor(ids))[hidden_idx]
      features = heads.features(hidden, m)
      expected_trig = F.cross_entropy(heads.trigger_head(features), copy.long())
      expected_len = F.smooth_l1_loss(
        heads.log_length(features[copy]).squeeze(-1), l[copy].float().log(),
      )
    torch.testing.assert_close(trig, expected_trig)
    torch.testing.assert_close(length, expected_len)
    (trig + length).backward()
    self.assertIsNone(backbone.embedding.weight.grad)
    self.assertGreater(heads.trigger_head[-1].weight.grad.norm().item(), 0.0)
    self.assertGreater(heads.length_head[-1].weight.grad.norm().item(), 0.0)

  def test_validation_is_deterministic_and_uses_the_weighted_loss(self):
    backbone = TinyBackbone()
    heads = CopyGenHeads(8, 0.1)
    examples = [self.example, training_example(self.row["turns"][0])]
    with torch.no_grad():
      heads.eval()
      losses = [train_loss(backbone, heads, e, device="cpu") for e in examples]
      expected = sum(float(t + 2 * length) for t, length in losses) / 2
    heads.train()
    with redirect_stdout(io.StringIO()):
      a = validate(backbone, heads, examples, len_weight=2, device="cpu")
      b = validate(backbone, heads, examples, len_weight=2, device="cpu")
    self.assertAlmostEqual(a, expected)
    self.assertEqual(a, b)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)
