from bisect import bisect_right
from collections import defaultdict

class StartIndex:
  def __init__(self, prompt_ids, min_copy):
    self.min_copy  = min_copy
    self.tokens    = list(prompt_ids)
    self.positions = defaultdict(list)
    for pos, token in enumerate(self.tokens):
      self.positions[token].append(pos)
    self.t = len(self.tokens)

  def extend(self, tokens):
    for token in tokens:
      self.positions[token].append(self.t)
      self.tokens.append(token)
      self.t += 1

  def candidates(self, next_id):
    positions = self.positions.get(next_id, ())
    count     = bisect_right(positions, self.t - self.min_copy)
    toks, t   = self.tokens, self.t
    out       = []
    for pos in positions[: count]:
      ov = 0
      while ov < pos and toks[pos - 1 - ov] == toks[t - 1 - ov]:
        ov += 1
      out.append((pos, ov))
    return out
