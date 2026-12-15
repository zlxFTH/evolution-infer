from ..engine.drafter import (
  Drafter, load_module, max_draft_len, pack_1d, pack_selected,
)
from .cache import KVCache, block_bytes, commit
from .model import Model
from .scheduler import Scheduler

class DSparkDrafter(Drafter):
  need_selected_hidden = True

  def __init__(self, model, embed_tokens, lm_head):
    self.model          = model
    self.embed_tokens   = embed_tokens
    self.lm_head        = lm_head
    self.conf_scheduler = Scheduler(model.params)
    self.cache          = None
    self.block_bytes    = block_bytes(model.params)

  @classmethod
  def build(cls, model, params):
    ds = load_module(
      Model(params), params.spec.dspark_ckpt,
      params.runtime.device, params.runtime.dtype,
    )
    return cls(ds, model.model.embed_tokens, model.lm_head)

  def init_cache(self, num_blocks):
    self.cache = KVCache(num_blocks, self.model)

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    spans        = ctx.gdn.spans
    packed, _, _ = pack_selected(selected_hidden, spans)
    pos          = pack_1d(ctx.positions, spans)
    slots        = pack_1d(ctx.kv_slots, spans)
    commit(self.model, self.cache, packed, pos, slots)

  def propose(self, list_seq, budget, temperature):
    btables     = [seq.block_table for seq in list_seq]
    ctx_lens    = [seq.num_cached_tokens for seq in list_seq]
    last_tokens = [seq.tokens[-1] for seq in list_seq]
    drafts, conf_probs, probs = self.model.draft(
      self.cache, btables, ctx_lens, last_tokens,
      self.embed_tokens, self.lm_head, temperature,
    )

    max_lens = [max_draft_len(seq, budget) for seq in list_seq]
    lengths  = self.conf_scheduler.schedule(conf_probs, max_lens)
    extras, draft_probs = {}, {}
    for row, (seq, draft, length) in enumerate(zip(list_seq, drafts, lengths)):
      take = min(length, budget)
      if take > 0:
        extras[seq.id] = list(draft[:take])
        if probs is not None:
          draft_probs[seq.id] = probs[row, :take]
        budget -= take
    return extras, draft_probs
