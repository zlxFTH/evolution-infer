import torch

from .. import dspark
from ..dspark import draft_graph as ds_graph
from ..dspark import scheduler as ds_scheduler
from ..dspark.cache import block_bytes as dspark_block_bytes
from ..engine.drafter import SessionDrafter, load_ckpt, pack_1d, pack_selected
from ..l_locator import commit_l_batch, session_bytes as l_session_bytes
from ..r_locator import commit_r_batch, session_bytes as r_session_bytes
from . import model as mix_model
from . import session as mix_session

class MixDrafter(SessionDrafter):
  need_selected_hidden = True

  def __init__(self, model, embed_tokens, lm_head):
    super().__init__()
    self.model          = model
    self.embed_tokens   = embed_tokens
    self.lm_head        = lm_head
    self.conf_scheduler = ds_scheduler.Scheduler(model.params)
    self.d_cache        = None
    self.draft_graph    = None
    self.draft_stream   = None
    self._pending_packed = None
    self.block_bytes    = dspark_block_bytes(model.params)
    self.session_bytes = (
      l_session_bytes(model.params) + r_session_bytes(model.params)
    )

  @classmethod
  def build(cls, model, params):
    spec = params.spec
    mix  = mix_model.Mix(params)
    assert spec.dspark_ckpt and spec.l_ckpt and spec.r_ckpt and spec.router_ckpt
    mix.load_components(
      load_ckpt(spec.dspark_ckpt),
      load_ckpt(spec.l_ckpt),
      load_ckpt(spec.r_ckpt),
      load_ckpt(spec.router_ckpt),
    )
    dev, dtype = params.runtime.device, params.runtime.dtype
    for mod in (mix.draft, mix.start, mix.end):
      mod.to(device=dev, dtype=dtype)
    mix.router.to(device=dev)
    mix.eval()
    mix.prepare()
    return cls(mix, model.model.embed_tokens, model.lm_head)

  def init_cache(self, num_blocks):
    self.d_cache = dspark.KVCache(num_blocks, self.model.draft)
    assert self.model.params.dspark.use_cuda_graph
    self.draft_graph = ds_graph.DraftGraphRunner(
      self.model.draft, self.d_cache, self.embed_tokens, self.lm_head,
      self.model.params, return_logits=True,
    )
    self.draft_stream = torch.cuda.Stream(
      device=self.model.params.runtime.device,
    )
    self.model.router.prepare(self.draft_graph)

  def _make(self, seq):
    return mix_session.MixSession(
      self.model, seq.tokens[:seq.num_prompt_tokens], seq.max_gen_tokens,
    )

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    spans = ctx.gdn.spans
    packed, out_spans, last_idx = pack_selected(selected_hidden, spans)
    pos   = pack_1d(ctx.positions, spans)
    slots = pack_1d(ctx.kv_slots, spans)

    self.draft_stream.wait_stream(torch.cuda.current_stream(pos.device))
    with torch.cuda.stream(self.draft_stream):
      dspark.commit(self.model.draft, self.d_cache, packed, pos, slots)

    l_s, r_s, list_tokens = [], [], []
    for seq, span in zip(list_seq, spans):
      sess, tokens = self._prepare(seq, span)
      l_s.append(sess.l_sess)
      r_s.append(sess.r_sess)
      list_tokens.append(tokens)

    self._pending_packed = (
      packed, pos, slots, out_spans, last_idx, l_s, r_s, list_tokens,
    )

  def _commit_lr(self):
    packed, _, _, spans, last, l_s, r_s, tokens = self._pending_packed
    commit_l_batch(self.model.start, l_s, tokens, packed, spans, last)
    commit_r_batch(self.model.end, r_s, packed, spans, last)

  def flush(self):
    if self._pending_packed is None:
      return
    self._commit_lr()
    cur = torch.cuda.current_stream(self.draft_stream.device)
    cur.wait_stream(self.draft_stream)
    self._pending_packed = None

  def launch_draft(self, ds_seqs):
    with torch.cuda.stream(self.draft_stream):
      bucket = self.draft_graph.replay(
        [seq.block_table for seq in ds_seqs],
        [seq.num_cached_tokens for seq in ds_seqs],
        [seq.tokens[-1] for seq in ds_seqs],
      )
    if self._pending_packed is not None:
      self._commit_lr()
    return bucket

  def route(self, bucket, seqs, groups):
    with torch.cuda.stream(self.draft_stream):
      out = self.model.router.online(bucket, seqs, groups)
    self._pending_packed = None
    return out

  def propose(self, list_seq, budget, temperature):
    return mix_session.propose_mix(self, list_seq, budget, temperature)
