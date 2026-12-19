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
    self.block_bytes    = dspark_block_bytes(model.params)
    self.session_bytes = (
      l_session_bytes(model.params) + r_session_bytes(model.params)
    )

  @classmethod
  def build(cls, model, params):
    spec = params.spec
    mix  = mix_model.Mix(params)
    mix.load_components(
      load_ckpt(spec.dspark_ckpt),
      load_ckpt(spec.l_ckpt),
      load_ckpt(spec.r_ckpt),
      load_ckpt(spec.router_ckpt),
    )
    dev, dtype = params.runtime.device, params.runtime.dtype
    mix = mix.to(device=dev, dtype=dtype).eval()
    mix.router.float()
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

  def _make(self, seq):
    return mix_session.MixSession(
      self.model, seq.tokens[:seq.num_prompt_tokens], seq.max_gen_tokens,
    )

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    spans = ctx.gdn.spans
    l_s, r_s, list_tokens = [], [], []
    for seq, span in zip(list_seq, spans):
      sess, tokens = self._prepare(seq, span)
      l_s.append(sess.l_sess)
      r_s.append(sess.r_sess)
      list_tokens.append(tokens)

    packed, out_spans, last_idx = pack_selected(selected_hidden, spans)
    pos   = pack_1d(ctx.positions, spans)
    slots = pack_1d(ctx.kv_slots, spans)
    commit_l_batch(
      self.model.start, l_s, list_tokens, packed, out_spans, last_idx,
    )
    commit_r_batch(self.model.end, r_s, packed, out_spans, last_idx)
    dspark.commit(self.model.draft, self.d_cache, packed, pos, slots)

  def propose(self, list_seq, budget, temperature):
    return mix_session.propose_mix(
      self.model, self.states, list_seq, budget, temperature,
      self.draft_graph, self.conf_scheduler, self.draft_stream,
    )
