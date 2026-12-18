from ..engine.drafter import (
  Drafter, load_module, max_draft_len, pack_1d, pack_selected,
)
from .cache import KVCache, block_bytes, commit
from .draft_graph import DraftGraphRunner
from . import model as ds_model
from . import scheduler as ds_scheduler

def draft_and_schedule(
  model, cache, draft_graph, scheduler, embed_tokens, lm_head,
  list_seq, ctx_lens, budget, temperature,
  already_eager=False, used_draft=0,
):
  btables     = [seq.block_table for seq in list_seq]
  last_tokens = [seq.tokens[-1] for seq in list_seq]
  if temperature == 0.0 and draft_graph is not None:
    drafts, conf_probs, probs = draft_graph.run(
      btables, ctx_lens, last_tokens,
    )
  else:
    drafts, conf_probs, probs = model.draft(
      cache, btables, ctx_lens, last_tokens, embed_tokens, lm_head, temperature,
    )

  max_lens = [max(0, max_draft_len(seq, budget)) for seq in list_seq]
  lengths  = scheduler.schedule(
    conf_probs, max_lens, already_eager=already_eager, used_draft=used_draft,
  )
  extras, draft_probs = {}, {}
  for row, (seq, draft, length) in enumerate(zip(list_seq, drafts, lengths)):
    take = min(length, budget)
    if take > 0:
      extras[seq.id] = list(draft[:take])
      if probs is not None:
        draft_probs[seq.id] = probs[row, :take]
      budget -= take
  return extras, draft_probs

class DSparkDrafter(Drafter):
  need_selected_hidden = True

  def __init__(self, model, embed_tokens, lm_head):
    self.model          = model
    self.embed_tokens   = embed_tokens
    self.lm_head        = lm_head
    self.conf_scheduler = ds_scheduler.Scheduler(model.params)
    self.cache          = None
    self.draft_graph    = None
    self.block_bytes    = block_bytes(model.params)

  @classmethod
  def build(cls, model, params):
    ds = load_module(
      ds_model.Model(params), params.spec.dspark_ckpt,
      params.runtime.device, params.runtime.dtype,
    )
    return cls(ds, model.model.embed_tokens, model.lm_head)

  def init_cache(self, num_blocks):
    self.cache = KVCache(num_blocks, self.model)
    if self.model.params.dspark.use_cuda_graph:
      self.draft_graph = DraftGraphRunner(
        self.model, self.cache, self.embed_tokens, self.lm_head,
        self.model.params,
      )

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    spans        = ctx.gdn.spans
    packed, _, _ = pack_selected(selected_hidden, spans)
    pos          = pack_1d(ctx.positions, spans)
    slots        = pack_1d(ctx.kv_slots, spans)
    commit(self.model, self.cache, packed, pos, slots)

  def propose(
    self, list_seq, budget, temperature, already_eager=False, used_draft=0,
  ):
    ctx_lens = [seq.num_cached_tokens for seq in list_seq]
    return draft_and_schedule(
      self.model, self.cache, self.draft_graph, self.conf_scheduler,
      self.embed_tokens, self.lm_head, list_seq, ctx_lens, budget, temperature,
      already_eager=already_eager, used_draft=used_draft,
    )
