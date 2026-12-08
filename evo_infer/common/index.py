from bisect import bisect_right
from collections import defaultdict

import torch

from .encoder import MIN_COPY

def _prompt_overlaps(ids):
  # Z values on the reversed prompt give the initial left overlaps in O(T).
  rev = list(reversed(ids))
  z = [0] * len(rev)
  lo = hi = 0
  for i in range(1, len(rev)):
    size = min(hi - i, z[i - lo]) if i < hi else 0
    while i + size < len(rev) and rev[size] == rev[i + size]:
      size += 1
    if i + size > hi:
      lo, hi = i, i + size
    z[i] = size
  return {len(rev) - i: size for i, size in enumerate(z) if size}

class StartIndex:
  def __init__(self, prompt_ids, min_copy):
    self.min_copy = min_copy
    self.positions = defaultdict(list)
    for pos, token in enumerate(prompt_ids):
      self.positions[token].append(pos)
    self.visible = len(prompt_ids)
    self.suffixes = _prompt_overlaps(prompt_ids)

  def extend(self, tokens):
    for token in tokens:
      positions = self.positions[token]
      previous = self.suffixes
      self.suffixes = {pos + 1: 1 + previous.get(pos, 0) for pos in positions}
      positions.append(self.visible)
      self.visible += 1

  def candidates(self, next_id):
    positions = self.positions.get(next_id, ())
    count = bisect_right(positions, self.visible - self.min_copy)
    return [(pos, self.suffixes.get(pos, 0)) for pos in positions[:count]]

def _match_length(tokens, t, pos, limit):
  length = 0
  while length < limit and tokens[pos + length] == tokens[t + length]:
    length += 1
  return length

def candidate_batch_cpu(tokens, prompt_len, anchors, min_copy):
  index = StartIndex(tokens[:prompt_len], min_copy)
  rows = [None] * len(anchors)
  for i in sorted(range(len(anchors)), key=lambda i: anchors[i][0]):
    t, left, right = anchors[i]
    index.extend(tokens[index.visible:t])
    candidates = index.candidates(tokens[t])
    positions = [p for p, _ in candidates]
    overlaps = [o for _, o in candidates]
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

def candidate_batch(x, tokens, prompt_len, anchors, min_copy):
  tensors = candidate_batch_cpu(tokens, prompt_len, anchors, min_copy)
  return tuple(t.to(x.device, non_blocking=True) for t in tensors)
