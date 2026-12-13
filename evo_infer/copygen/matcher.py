from collections import defaultdict

class SuffixMatcher:
  def __init__(self, prompt_ids):
    self.tokens  = []
    self.ends    = defaultdict(list)
    self.lengths = {}
    self.longest = 0
    self.add_context(prompt_ids)

  def add_context(self, ids):
    self.lengths = {}
    self.longest = 0
    for tok in ids:
      self.tokens.append(tok)
      self.ends[tok].append(len(self.tokens))

  def append(self, tok):
    self.lengths = {
      end: 1 + self.lengths.get(end - 1, 0)
      for end in self.ends.get(tok, ())
    }
    self.longest = max(self.lengths.values(), default=0)
    self.tokens.append(tok)
    self.ends[tok].append(len(self.tokens))

  def candidates(self, max_candidates):
    if not self.longest:
      return []
    limit = len(self.tokens)
    out   = []
    for end, length in self.lengths.items():
      if length == self.longest and end < limit:
        out.append(end)
        if len(out) == max_candidates:
          break
    return out
