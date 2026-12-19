from .engine.drafter import (
  SessionDrafter, load_module, max_draft_len, pack_selected,
)
from .l_locator import (
  LLocator, LSession, commit_l_batch, session_bytes as l_session_bytes,
)
from .r_locator import (
  RLocator, RSession, commit_r_batch, session_bytes as r_session_bytes,
)

class CopyLocatorDrafter(SessionDrafter):
  need_selected_hidden = True

  def __init__(self, l_locator, r_locator):
    super().__init__()
    self.l_locator       = l_locator
    self.r_locator       = r_locator
    self.min_copy        = l_locator.params.spec.min_copy
    self.session_bytes   = (
      l_session_bytes(l_locator.params) + r_session_bytes(r_locator.params)
    )

  @classmethod
  def build(cls, model, params):
    assert params.spec.l_ckpt and params.spec.r_ckpt
    dev, dtype = params.runtime.device, params.runtime.dtype
    l_loc = load_module(LLocator(params), params.spec.l_ckpt, dev, dtype)
    r_loc = load_module(RLocator(params), params.spec.r_ckpt, dev, dtype)
    return cls(l_loc, r_loc)

  def _make(self, seq):
    prompt = seq.tokens[:seq.num_prompt_tokens]
    return (
      LSession(self.l_locator, prompt, seq.max_gen_tokens),
      RSession(self.r_locator, prompt, seq.max_gen_tokens),
    )

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    spans = ctx.gdn.spans
    l_s, r_s, list_tokens = [], [], []
    for seq, span in zip(list_seq, spans):
      (l_sess, r_sess), tokens = self._prepare(seq, span)
      l_s.append(l_sess)
      r_s.append(r_sess)
      list_tokens.append(tokens)

    packed, out_spans, last_idx = pack_selected(selected_hidden, spans)
    commit_l_batch(
      self.l_locator, l_s, list_tokens, packed, out_spans, last_idx,
    )
    commit_r_batch(self.r_locator, r_s, packed, out_spans, last_idx)

  def propose(self, list_seq, budget, temperature):
    eligible, l_sessions, next_tokens = [], [], []
    for seq in list_seq:
      max_len   = max_draft_len(seq, budget)
      l_sess, _ = self.states[seq.id]
      if max_len + 1 >= self.min_copy and l_sess.t >= self.min_copy:
        eligible.append(seq)
        l_sessions.append(l_sess)
        next_tokens.append(seq.tokens[-1])

    tops = (
      self.l_locator.locate_batch(l_sessions, next_tokens, 1)
      if eligible else []
    )
    r_seqs, r_sessions, r_starts, r_maxs = [], [], [], []
    for seq, top in zip(eligible, tops):
      if not top:
        continue
      l = top[0][0]
      max_len = max_draft_len(seq, budget)
      r_sess = self.states[seq.id][1]
      if max_len + 1 < self.min_copy or r_sess.t - l < self.min_copy:
        continue
      r_seqs.append(seq)
      r_sessions.append(r_sess)
      r_starts.append(l)
      r_maxs.append(max_len)

    r_ends = (
      self.r_locator.locate_batch(r_sessions, r_starts, r_maxs)
      if r_sessions else []
    )
    extras = {}
    for seq, l, r in zip(r_seqs, r_starts, r_ends):
      if r - l < self.min_copy or budget <= 0:
        continue
      max_len = max_draft_len(seq, budget)
      if max_len + 1 < self.min_copy:
        continue
      extra = seq.tokens[l + 1 : min(r, l + 1 + max_len)]
      if extra:
        extras[seq.id] = extra
        budget -= len(extra)
    return extras, {}
