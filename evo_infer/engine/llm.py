import torch

from .context import ForwardContext
from .decode_graph import DecodeGraphRunner
from ..cache.block_manager import BlockManager, auto_num_blocks
from ..cache.cache import PagedCache
from ..dspark.cache import copy_prefix
from .drafter import build_drafter
from .sampling import sample_tokens, verify_draft, verify_greedy
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus
from . import verify_graph as vg
from ..ops.gdn.replay import build_replay

class LLM:
  def __init__(self, model, params):
    self.model   = model
    self.params  = params
    self.drafter = build_drafter(model, params)
    if self.drafter is None:
      self.need_selected_hidden = False
      block_bytes               = 0
      reserve_bytes             = 0
    else:
      self.need_selected_hidden = self.drafter.need_selected_hidden
      block_bytes               = self.drafter.block_bytes
      reserve_bytes             = self.drafter.session_bytes
    vg_cls = vg.SmallTVerifyGraphRunner if params.spec.mode == 'mix' else None
    if vg_cls:
      reserve_bytes += vg_cls.reserve_bytes(params)

    self.num_kvcache_blocks = auto_num_blocks(
      params, block_bytes, reserve_bytes,
    )
    if vg_cls:
      bs = params.cache.block_size
      pages = (params.runtime.max_tot_tokens + bs - 1) // bs
      cap = params.scheduler.max_seqs * pages
      self.num_kvcache_blocks = min(self.num_kvcache_blocks, cap)
    self.cache              = PagedCache(self.num_kvcache_blocks, params)
    self.decode_graph       = DecodeGraphRunner(
      self.model, self.cache, params, self.need_selected_hidden,
    )
    self.verify_graph = vg_cls(model, self.cache, params) if vg_cls else None
    if self.drafter is not None:
      self.drafter.init_cache(self.num_kvcache_blocks)
      self._replay = build_replay(self.model, self.cache, params)
    self.block_manager      = BlockManager(
      self.num_kvcache_blocks, params, self.cache,
    )
    assert self.num_kvcache_blocks >= (
      params.scheduler.max_seqs
      * self.block_manager.calc_num_blocks(params.runtime.max_tot_tokens)
    )
    self.scheduler          = Scheduler(params, self.block_manager)
    self._replay_stream     = torch.cuda.Stream(device=params.runtime.device)
    self._pending_replay    = None

  def gen_seq(self, tokens, max_gen_tokens):
    max_gen_tokens = min(
      max_gen_tokens,
      max(0, self.params.runtime.max_tot_tokens - len(tokens)),
    )
    seq = Sequence(tokens, max_gen_tokens)

    assert seq.num_tokens
    assert max_gen_tokens >= 0
    if max_gen_tokens == 0:
      seq.status = SequenceStatus.DONE
      return seq
    assert (
      self.block_manager.calc_num_blocks(seq.num_tokens + 1)
      <= self.num_kvcache_blocks
    )

    self.scheduler.add(seq)
    return seq

  def _alt_gdn(self, slot):
    n = self.params.scheduler.max_seqs
    return slot + n if slot < n else slot - n

  def _sample_and_append(self, list_seq, logits):
    tokens, _ = sample_tokens(logits, self.params.runtime.temperature)
    for seq, token in zip(list_seq, tokens.tolist()):
      seq.tokens.append(token)
      if self.params.model.is_eos(token):
        seq.status = SequenceStatus.DONE

  def _trim_eos(self, seq, output):
    for i, token in enumerate(output):
      if self.params.model.is_eos(token):
        del seq.tokens[seq.num_tokens - len(output) + i + 1:]
        seq.status = SequenceStatus.DONE
        return

  def _verify(self, list_seq, ctx, logits, extras, draft_probs, shadows):
    temp  = self.params.runtime.temperature
    picks = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    spans = iter(ctx.gdn.spans)
    commit_spans, r_in, r_out, r_spans = [], [], [], []

    for seq in list_seq:
      start, end = next(spans)
      extra = extras.get(seq.id, ())
      if picks is not None:
        output, accepted = verify_greedy(picks[start:end], extra)
      else:
        output, accepted = verify_draft(
          logits[start:end], extra, draft_probs.get(seq.id), temp,
        )

      shadow = shadows.get(seq.id)
      promote = False
      if shadow:
        lo, hi = next(spans)
        ds_output, ds_accept = verify_greedy(picks[lo:hi], shadow.draft)
        promote = ds_accept > accepted or (
          ds_accept == accepted and shadow.primary
        )
        if promote:
          start, extra = lo, shadow.draft
          output, accepted = ds_output, ds_accept

      span = (start, start + accepted + 1)
      commit_spans.append(span)
      seq.tokens.extend(output)
      self._trim_eos(seq, output)
      done = (
        seq.status is SequenceStatus.DONE
        or seq.num_gen_tokens >= seq.max_gen_tokens
      )
      if shadow:
        prefix = self.block_manager.release_shadow(
          seq, shadow.table, shadow.slot, promote and not done,
        )
        if prefix:
          copy_prefix(self.drafter.d_cache, *prefix)
      if done or not extra:
        continue
      rejected = accepted < len(extra)
      if rejected:
        self.block_manager.resize(seq.block_table, seq.num_tokens - 1)
      out_slot = self._alt_gdn(seq.gdn)
      if rejected or promote:
        r_in.append(seq.gdn)
        r_out.append(out_slot)
        r_spans.append(span)
      seq.gdn = out_slot
    return commit_spans, r_in, r_out, r_spans

  def _finish(self, seqs, final, selected, ctx):
    for seq in seqs:
      seq.num_scheduled_tokens = 0
    if self.drafter is not None:
      live, spans = [], []
      for seq, span in zip(seqs, ctx.gdn.spans, strict=True):
        if (
          seq.status is not SequenceStatus.DONE
          and seq.num_gen_tokens < seq.max_gen_tokens
        ):
          live.append(seq)
          spans.append(span)
      if live:
        ctx.gdn.spans = spans
        self.drafter.commit(live, final, selected, ctx)
      if len(live) != len(seqs):
        self._sync_replay()
    for seq in seqs:
      if (
        seq.status is not SequenceStatus.DONE
        and seq.num_gen_tokens < seq.max_gen_tokens
      ):
        seq.num_cached_tokens = seq.num_tokens - 1

  def _sync_replay(self):
    if self.params.spec.mode == 'mix':
      self.drafter.flush()
    if self._pending_replay is not None:
      dev = self.params.runtime.device
      torch.cuda.current_stream(dev).wait_stream(self._replay_stream)
      self._pending_replay = None

  def _prefill(self, list_seq):
    self._sync_replay()
    ctx = ForwardContext.build(
      list_seq, self.params, True, self.need_selected_hidden,
    )
    logits, final_hidden, selected_hidden = self.model(
      ctx, self.cache, last_only=True,
    )

    self._sample_and_append(list_seq, logits)
    self._finish(list_seq, final_hidden, selected_hidden, ctx)

  def _decode(self, list_seq):
    self._sync_replay()
    logits = self.decode_graph.run(list_seq)

    for seq in list_seq:
      seq.num_cached_tokens += 1
      seq.num_scheduled_tokens = 0
    self._sample_and_append(list_seq, logits)

  def _spec(self, list_seq):
    temp   = self.params.runtime.temperature
    budget = self.params.runtime.max_tot_tokens - len(list_seq)
    extras, metadata = self.drafter.propose(list_seq, budget, temp)
    self._sync_replay()
    if not extras:
      logits, final_hidden, selected_hidden, ctx = self.decode_graph.run(
        list_seq, return_full=True,
      )
      self._sample_and_append(list_seq, logits)
      self._finish(list_seq, final_hidden, selected_hidden, ctx)
      return
    if self.params.spec.mode == 'mix':
      self._verify_batch(list_seq, extras, metadata, None)
    else:
      self._verify_batch(list_seq, extras, None, metadata)

  def _verify_batch(self, list_seq, extras, pairs, draft_probs):
    logits, final_hidden, selected_hidden, ctx, shadows = vg.verify_forward(
      list_seq, extras, pairs, self.block_manager, self._alt_gdn,
      self.need_selected_hidden, self.model, self.verify_graph,
    )
    commit_spans, r_in, r_out, r_spans = self._verify(
      list_seq, ctx, logits, extras, draft_probs, shadows,
    )
    del logits

    if r_in:
      cur = torch.cuda.current_stream(self.params.runtime.device)
      self._replay_stream.wait_stream(cur)
      with torch.cuda.stream(self._replay_stream):
        self._replay.run(r_in, r_out, r_spans, ctx.gdn_trace)
      self._pending_replay = ctx.gdn_trace

    ctx.gdn.spans = commit_spans
    self._finish(list_seq, final_hidden, selected_hidden, ctx)

  @torch.inference_mode()
  def step(self):
    list_seq, is_prefill = self.scheduler.schedule()
    if is_prefill:
      self._prefill(list_seq)
    elif self.drafter is None:
      self._decode(list_seq)
    else:
      self._spec(list_seq)
    done = self.scheduler.upd_status(list_seq)
    if self.drafter is not None:
      for seq in done:
        self.drafter.remove(seq.id)

  def generate(self, list_tokens, list_max_gen_tokens):
    list_seq = [
      self.gen_seq(tokens, max_gen)
      for tokens, max_gen in zip(
        list_tokens, list_max_gen_tokens, strict=True,
      )
    ]
    while any(seq.status is not SequenceStatus.DONE for seq in list_seq):
      self.step()
    self._sync_replay()
    return [seq.tokens[seq.num_prompt_tokens :] for seq in list_seq]
