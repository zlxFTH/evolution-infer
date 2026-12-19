import torch

from .context import ForwardContext
from .decode_graph import DecodeGraphRunner
from ..cache.block_manager import BlockManager, auto_num_blocks
from ..cache.cache import PagedCache
from .drafter import build_drafter
from .sampling import sample_tokens, verify_draft, verify_greedy
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus
from ..ops.gdn import GDNContext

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

    self.num_kvcache_blocks = auto_num_blocks(
      params, block_bytes, reserve_bytes,
    )
    self.cache              = PagedCache(self.num_kvcache_blocks, params)
    self.decode_graph       = DecodeGraphRunner(
      self.model, self.cache, params, self.need_selected_hidden,
    )
    if self.drafter is not None:
      self.drafter.init_cache(self.num_kvcache_blocks)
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

  def _replay_gdn(self, in_ids, out_ids, spans, gdn_trace):
    dev  = self.params.runtime.device
    lens = [end - start for start, end in spans]
    gdn  = GDNContext.build(lens, in_ids, dev, out_ids)
    idx  = (
      torch.cat([
        torch.arange(s, e, dtype=torch.long, device=dev) for s, e in spans
      ])
      if len(spans) > 1 else None
    )

    for layer_id, layer in enumerate(self.model.model.layers):
      if layer.is_full:
        continue
      raw_qkv, raw_a, raw_b = gdn_trace[layer_id]
      if idx is None:
        s, e = spans[0]
        qkv, a, b = raw_qkv[s:e], raw_a[s:e], raw_b[s:e]
      else:
        qkv = raw_qkv.index_select(0, idx)
        a   = raw_a.index_select(0, idx)
        b   = raw_b.index_select(0, idx)
      layer.linear_attn.replay_gdn(qkv, a, b, self.cache, gdn)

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

  def _verify(self, list_seq, ctx, logits, extras, draft_probs, out_gdn_ids):
    temp  = self.params.runtime.temperature
    picks = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    commit_spans, r_in, r_out, r_spans = [], [], [], []

    for seq, (start, end), out_slot in zip(
      list_seq, ctx.gdn.spans, out_gdn_ids,
    ):
      extra = extras.get(seq.id, ())
      if picks is not None:
        output, accepted = verify_greedy(picks[start:end], extra)
      else:
        output, accepted = verify_draft(
          logits[start:end], extra, draft_probs.get(seq.id), temp,
        )

      keep = accepted + 1
      seq.num_scheduled_tokens = 0
      commit_spans.append((start, start + keep))

      if accepted < len(extra):
        del seq.tokens[seq.num_cached_tokens + keep:]
        self.block_manager.sync(seq)
        r_in.append(seq.gdn)
        r_out.append(out_slot)
        r_spans.append((start, start + keep))

      seq.gdn = out_slot
      seq.tokens.append(output[-1])
      self._trim_eos(seq, output)
    return commit_spans, r_in, r_out, r_spans

  def _sync_replay(self):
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

    if self.drafter is not None:
      self.drafter.commit(list_seq, final_hidden, selected_hidden, ctx)

    for seq in list_seq:
      seq.num_cached_tokens = seq.num_tokens
      seq.num_scheduled_tokens = 0
    self._sample_and_append(list_seq, logits)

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
    extras, draft_probs = self.drafter.propose(list_seq, budget, temp)
    self._sync_replay()
    if not extras:
      logits, final_hidden, selected_hidden, ctx = self.decode_graph.run(
        list_seq, return_full=True,
      )
      self.drafter.commit(list_seq, final_hidden, selected_hidden, ctx)
      for seq in list_seq:
        seq.num_cached_tokens += 1
        seq.num_scheduled_tokens = 0
      self._sample_and_append(list_seq, logits)
      return
    for seq in list_seq:
      extra = extras.get(seq.id)
      if extra:
        seq.tokens.extend(extra)
        self.block_manager.sync(seq)
        seq.num_scheduled_tokens = len(extra) + 1

    out_gdn_ids = [
      self._alt_gdn(seq.gdn) if seq.num_scheduled_tokens > 1 else seq.gdn
      for seq in list_seq
    ]

    ctx = ForwardContext.build(
      list_seq, self.params, False, self.need_selected_hidden, out_gdn_ids,
    )
    logits, final_hidden, selected_hidden = self.model(
      ctx, self.cache, last_only=False,
    )
    commit_spans, r_in, r_out, r_spans = self._verify(
      list_seq, ctx, logits, extras, draft_probs, out_gdn_ids,
    )
    del logits

    if r_in:
      cur = torch.cuda.current_stream(self.params.runtime.device)
      self._replay_stream.wait_stream(cur)
      with torch.cuda.stream(self._replay_stream):
        self._replay_gdn(r_in, r_out, r_spans, ctx.gdn_trace)
      self._pending_replay = ctx.gdn_trace

    ctx.gdn.spans = commit_spans
    self.drafter.commit(list_seq, final_hidden, selected_hidden, ctx)
    for seq, (start, end) in zip(list_seq, commit_spans):
      seq.num_cached_tokens += end - start
    del final_hidden, selected_hidden, draft_probs

  @torch.inference_mode()
  def step(self):
    list_seq, is_prefill = self.scheduler.schedule()
    if is_prefill:
      self._prefill(list_seq)
    elif self.drafter is None:
      self._decode(list_seq)
    else:
      self._spec(list_seq)
    if self._pending_replay is not None and any(
      s.status is SequenceStatus.DONE or s.num_gen_tokens >= s.max_gen_tokens
      for s in list_seq
    ):
      self._sync_replay()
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
