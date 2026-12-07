from bisect import bisect_right
from collections import defaultdict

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
  def __init__(self, prompt_ids, min_copy=MIN_COPY):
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
