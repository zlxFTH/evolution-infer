from ..engine.drafter import SessionDrafter, load_module, max_draft_len
from .heads import CopyGenHeads
from .session import CopyGenSession

class CopyGenDrafter(SessionDrafter):
  def __init__(self, heads):
    super().__init__()
    self.heads    = heads
    self.min_copy = heads.params.spec.min_copy

  @classmethod
  def build(cls, model, params):
    heads = load_module(
      CopyGenHeads(params, dropout=0.0),
      params.spec.copygen_ckpt,
      params.runtime.device,
      params.runtime.dtype,
    )
    return cls(heads)

  def _make(self, seq):
    return CopyGenSession(self.heads, seq.tokens[:seq.num_prompt_tokens])

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    for seq, span in zip(list_seq, ctx.gdn.spans):
      sess, tokens = self._prepare(seq, span)
      sess.commit(tokens, final_hidden[span[1] - 1])

  def propose(self, list_seq, budget, temperature):
    extras = {}
    for seq in list_seq:
      max_len = max_draft_len(seq, budget)
      if max_len + 1 < self.min_copy:
        continue

      last  = seq.tokens[-1]
      draft = self.states[seq.id].propose(last, max_len + 1)
      if len(draft) < self.min_copy or draft[0] != last:
        continue

      extra = list(draft[1 : 1 + max_len])
      if extra:
        extras[seq.id] = extra
        budget -= len(extra)
    return extras, {}
