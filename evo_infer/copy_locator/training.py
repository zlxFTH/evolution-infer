import torch
import torch.nn.functional as F

from .common import BLOCK_SIZE, StartIndex, summarize_blocks

IGNORE_TARGET = -100

class Anchors:
  def __init__(self, x, anchors):
    self.visible, self.left, self.right = x.new_tensor(
      anchors, dtype=torch.long,
    ).reshape(-1, 3).T
    self.positive = self.left >= 0

  def ends(self):
    return (
      self.visible[self.positive], self.left[self.positive],
      self.right[self.positive],
    )

def _match_length(tokens, t, pos, limit):
  length = 0
  while length < limit and tokens[pos + length] == tokens[t + length]:
    length += 1
  return length

def candidate_batch_cpu(tokens, prompt_len, anchors, min_copy, *, dense=False):
  index = StartIndex(tokens[:prompt_len], min_copy)
  rows = [None] * len(anchors)
  for i in sorted(range(len(anchors)), key=lambda i: anchors[i][0]):
    t, left, right = anchors[i]
    index.extend(tokens[index.visible:t])
    candidates = index.dense() if dense else index.candidates(tokens[t])
    positions = [p for p, _ in candidates]
    overlaps = [o for _, o in candidates]
    lengths = []
    if not dense:
      limit = right - left if left >= 0 else 0
      lengths = [
        _match_length(tokens, t, p, min(t - p, limit)) for p in positions
      ]
    rows[i] = positions, overlaps, lengths
  width = max(1, max((len(p) for p, _, _ in rows), default=0))

  def tensor(column, pad):
    values = [r[column] + [pad] * (width - len(r[column])) for r in rows]
    return torch.tensor(values, dtype=torch.long).reshape(-1, width)

  return tensor(0, -1), tensor(1, 0), tensor(2, 0)

def candidate_batch(x, tokens, prompt_len, anchors, min_copy, *, dense=False):
  tensors = candidate_batch_cpu(
    tokens, prompt_len, anchors, min_copy, dense=dense,
  )
  return tuple(t.to(x.device, non_blocking=True) for t in tensors)

def ce(logits, targets):
  return F.cross_entropy(
    logits, targets, reduction="sum", ignore_index=IGNORE_TARGET,
  )

def two_stage_end_losses(locator, x, batch, *, q=None):
  visible, left, right = batch.ends()
  if not len(left):
    return {k: x.new_zeros(()) for k in ("end_block", "end_tok")}
  block, offset = (right - 1) // BLOCK_SIZE, (right - 1) % BLOCK_SIZE
  head = locator.end_head
  h = head.span_features(x)
  scores, prefix = head.end_blocks(
    x, h, visible, left, *summarize_blocks(h), q=q,
  )
  tokens = head.end_tokens(h, visible, left, block, prefix)
  return {"end_block": ce(scores, block), "end_tok": ce(tokens, offset)}
