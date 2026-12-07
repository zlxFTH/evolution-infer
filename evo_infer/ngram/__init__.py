class NGram:
  def __init__(self, ngram_size, draft_len):
    assert ngram_size >= 1 and draft_len >= 1
    self.ngram_size = ngram_size
    self.draft_len  = draft_len
    self.tokens     = []
    self.index      = {}

  def commit(self, ids):
    for token in ids:
      cur = len(self.tokens)
      self.tokens.append(token)
      if cur >= self.ngram_size:
        key = tuple(self.tokens[cur - self.ngram_size : cur])
        self.index[key] = cur

  def propose(self, next_id, max_draft_len):
    if max_draft_len <= 0 or len(self.tokens) < self.ngram_size - 1:
      return []
    n = self.ngram_size
    key = (next_id,) if n == 1 else (*self.tokens[-(n - 1) :], next_id)
    start = self.index.get(key)
    if start is None:
      return []
    end = min(len(self.tokens), start + min(self.draft_len, max_draft_len))
    return self.tokens[start : end]
