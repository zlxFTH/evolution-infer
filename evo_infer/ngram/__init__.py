from collections import defaultdict

class NGramSession:
  def __init__(self, ngram_size=4, draft_len=16):
    assert ngram_size >= 1 and draft_len >= 1
    self.ngram_size = ngram_size
    self.draft_len = draft_len
    self.tokens = []
    self.index = defaultdict(list)

  @property
  def visible(self):
    return len(self.tokens)

  def commit(self, ids):
    for token in ids:
      cur = len(self.tokens)
      self.tokens.append(token)
      if cur >= self.ngram_size:
        key = tuple(self.tokens[cur - self.ngram_size:cur])
        self.index[key].append(cur)

  def propose(self, next_id, max_extra):
    if max_extra <= 0:
      return []
    n = self.ngram_size
    if n == 1:
      key = (next_id,)
    else:
      if len(self.tokens) < n - 1:
        return []
      key = (*self.tokens[-(n - 1):], next_id)
    matches = self.index.get(key)
    if not matches:
      return []
    start = matches[-1]
    end = min(len(self.tokens), start + min(self.draft_len, max_extra))
    return self.tokens[start:end]

__all__ = ["NGramSession"]
