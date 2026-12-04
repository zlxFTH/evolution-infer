import io
import random
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copy_locator import (
  HIDDEN_LAYERS, VERSIONS, create_locator, get_loss_fn,
)
from evo_infer.copy_locator import train as locator_train
from evo_infer.copy_locator.cache import token_ids
from evo_infer.copy_locator.train import (
  backward_row, microbatch_size, prompt_length, sample_anchors,
)
from evo_infer.copygen import CopyGenHeads, MIN_COPY, MIN_MATCH
from evo_infer.copygen.train import train_loss, training_example, validate

DIMS = {"d_model": 8, "d": 8, "d_span": 4}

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
    self.tokens, self.segments, self.anchors = sample_anchors(
      LOCATOR_ROW, random.Random(17), 32, 5,
    )
    self.hidden = tuple(
      torch.randn(len(self.segments), DIMS["d_model"]) for _ in HIDDEN_LAYERS
    )

  def test_tokens_and_anchor_offsets(self):
    first, second = LOCATOR_ROW["turns"]
    prefix = first["prompt_ids"] + first["cot_ids"] + first["output_ids"]
    suffix = second["prompt_ids"] + second["cot_ids"] + second["output_ids"]
    self.assertEqual(token_ids(first), prefix)
    self.assertEqual(token_ids(LOCATOR_ROW), prefix + suffix)
    self.assertEqual(self.tokens, prefix + suffix)
    self.assertEqual(prompt_length(LOCATOR_ROW), 13)
    self.assertEqual(self.segments, (
      [0] * 13 + [1] * 12 + [2] + [0] * 8 + [1] * 5 + [2] * 5
    ))
    expected = {(13 + i, i, 11) for i in range(7)}
    expected.update({
      (24, -1, -1), (25, -1, -1), (34, 13, 18), (39, 26, 31), (44, -1, -1),
    })
    self.assertEqual(len(self.anchors), len(expected))
    self.assertEqual(set(self.anchors), expected)

  def test_multiturn_losses_are_finite(self):
    segments = torch.tensor(self.segments)
    for version in VERSIONS:
      with self.subTest(version=version):
        locator = create_locator(version, **DIMS)
        x = locator(self.hidden, segments)
        losses = get_loss_fn(version)(
          locator, x, self.tokens, prompt_length(LOCATOR_ROW), self.anchors,
        )
        self.assertTrue(all(value.isfinite() for value in losses.values()))
        sum(losses.values()).backward()
        grad = locator.seg_emb.weight.grad
        self.assertTrue(grad.isfinite().all())
        self.assertTrue((grad.abs().sum(1) > 0).all())

  def test_dense_microbatch_gradients_match_full_batch(self):
    locator = create_locator("v0", **DIMS)
    split_locator = deepcopy(locator)
    segments = torch.tensor(self.segments)
    p_len = prompt_length(LOCATOR_ROW)
    # The appended tail is never visible at any of these anchors.
    tokens = self.tokens + [99] * (16384 - len(self.tokens))
    n = len(self.anchors) + 9
    n_pos = sum(left >= 0 for _, left, _ in self.anchors) + 2
    full = backward_row(
      locator, locator(self.hidden, segments), tokens, p_len, self.anchors,
      get_loss_fn("v0"), n, n_pos, len(self.anchors),
    )
    loss_fn = Mock(wraps=get_loss_fn("v0"))
    split = backward_row(
      split_locator, split_locator(self.hidden, segments), tokens, p_len,
      self.anchors, loss_fn, n, n_pos,
      microbatch_size(tokens, self.anchors, dense=True),
    )
    self.assertEqual([len(c.args[-1]) for c in loss_fn.call_args_list], [8, 4])
    torch.testing.assert_close(dict(split), dict(full))
    for a, b in zip(locator.parameters(), split_locator.parameters()):
      torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)

  def test_validation_uses_first_prompt_and_weights_by_anchors(self):
    locator = create_locator("v2", **DIMS)
    rows = [
      dict(LOCATOR_ROW, domain=k, count=n) for k, n in (("a", 4), ("b", 8))
    ]

    def sample(row, rng, count, min_copy):
      self.assertEqual(count, 16)
      return sample_anchors(row, rng, row["count"], min_copy)

    def loss_fn(model, x, tokens, prompt_len, anchors):
      self.assertEqual(prompt_len, 13)
      factor = len(anchors) / 4
      positives = sum(left >= 0 for _, left, _ in anchors)
      return {
        "start": x.new_tensor(factor * len(anchors)),
        "end": x.new_tensor(factor * positives),
      }

    with TemporaryDirectory() as tmp:
      path = Path(tmp) / "hidden.pt"
      torch.save(self.hidden, path)
      with (
        patch.object(locator_train, "sample_anchors", side_effect=sample),
        redirect_stdout(io.StringIO()) as log,
      ):
        actual = locator_train.validate(
          locator, [(row, path) for row in rows], loss_fn, anchors_per_row=16,
        )
    self.assertIsInstance(actual, float)
    self.assertAlmostEqual(actual, (4 * 2 + 8 * 4) / 12)
    for domain in ("a", "b"):
      self.assertIn(f"val {domain} recall=", log.getvalue())
    for metric in ("prefix_match", "oracle_l_end_exact", "end_long"):
      self.assertIn(metric, log.getvalue())

class TinyBackbone(nn.Module):
  def __init__(self):
    super().__init__()
    self.embedding = nn.Embedding(10, 8)

  def forward(self, ids, *, use_cache):
    return SimpleNamespace(last_hidden_state=self.embedding(ids))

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
    heads = CopyGenHeads(8, dropout=0.0)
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
    heads = CopyGenHeads(8)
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
