import torch
import torch.nn.functional as F

from ..utils.data import conversation_spans, copy_positions
from ..utils.locator import backward_chunks
from ..utils.ops import gated_mlp, gdn_forward_seq

R_LABEL_BATCH_SIZE = 16

def r_labels(row, min_copy):
  tokens, _, copy_segs = conversation_spans(row)
  return tokens, list(copy_positions(copy_segs, min_copy))

def make_r_item(min_copy):
  def build(row, _rng):
    tokens, labels = r_labels(row, min_copy)
    return {"tokens": tokens, "labels": labels} if labels else None

  return build

def r_forward_scores(locator, x, l, end, q):
  out  = gdn_forward_seq(locator.gdn, torch.cat((q, x[l : end]), dim=0))
  feat = out[1 :]
  return gated_mlp(
    locator.stop_head, torch.cat((feat, q.expand_as(feat)), dim=-1),
  ).squeeze(-1)

def r_loss(locator, x, labels, q):
  min_copy = locator.params.spec.min_copy
  total    = x.new_zeros(())

  for i, (t, l, r) in enumerate(labels):
    end = min(r + 1, t)
    if end - l <= min_copy:
      continue
    s       = r_forward_scores(locator, x, l, end, q[i : i + 1])[min_copy :]
    targets = torch.zeros_like(s)
    if r < t:
      targets[-1] = 1.0
    total = total + F.binary_cross_entropy_with_logits(
      s, targets, reduction="sum",
    )
  return total

def backward_r(locator, x, labels, num_pos, batch_size, q):
  return backward_chunks(
    x, q, labels, num_pos, batch_size,
    lambda f, y, qc, _: {"end": r_loss(locator, f, y, qc)},
  )
