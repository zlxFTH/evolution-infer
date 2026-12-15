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

class NGramDrafter:
  need_selected_hidden = False
  block_bytes   = 0
  session_bytes = 0

  def __init__(self, ngram_size, draft_len):
    self.ngram_size = ngram_size
    self.draft_len  = draft_len
    self.states     = {}

  @classmethod
  def build(cls, model, params):
    return cls(params.spec.ngram_size, params.spec.ngram_draft)

  def init_cache(self, num_blocks):
    pass

  def remove(self, seq_id):
    self.states.pop(seq_id, None)

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    for seq, (start, end) in zip(list_seq, ctx.gdn.spans):
      sess = self.states.get(seq.id)
      if sess is None:
        sess = NGram(self.ngram_size, self.draft_len)
        self.states[seq.id] = sess
      cached = seq.num_cached_tokens
      sess.commit(seq.tokens[cached:cached + end - start])

  def propose(self, list_seq, budget, temperature):
    extras = {}
    for seq in list_seq:
      max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
      if max_len <= 0:
        continue
      draft = self.states[seq.id].propose(seq.tokens[-1], max_len)
      if draft:
        extras[seq.id] = draft
        budget -= len(draft)
    return extras, {}
