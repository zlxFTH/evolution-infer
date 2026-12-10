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

def match_length(tokens, pos, t, limit):
  length = 0
  while length < limit and tokens[pos + length] == tokens[t + length]:
    length += 1
  return length

def build_candidates(tokens, prompt_len, labels, min_copy, max_len):
  index = StartIndex(tokens[: prompt_len], min_copy)
  rows  = [None] * len(labels)
  for i in sorted(range(len(labels)), key=lambda idx: labels[idx][0]):
    t, turn_end, _ = labels[i]
    index.extend(tokens[index.t : t])
    cands = index.candidates(tokens[t])
    pos   = [p for p, _ in cands]
    ov    = [o for _, o in cands]
    lens  = [
      match_length(tokens, p, t, min(t - p, turn_end - t, max_len))
      for p in pos
    ]
    rows[i] = (pos, ov, lens)
  return rows
