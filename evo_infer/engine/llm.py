import torch

from .context import ForwardContext
from .decode_graph import DecodeGraphRunner
from ..cache.block_manager import BlockManager, auto_num_blocks, calc_gdn_bytes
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
      reserve_bytes = calc_gdn_bytes(params) + self.drafter.session_bytes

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

  def _replay_gdn(self, gdn_ids, spans, gdn_trace):
    dev  = self.params.runtime.device
    lens = [end - start for start, end in spans]
    gdn  = GDNContext.build(lens, gdn_ids, dev)
    m    = self.params.model
    z    = torch.zeros(
      (sum(lens), m.v_dim), dtype=self.params.runtime.dtype, device=dev,
    )

    for layer_id, layer in enumerate(self.model.model.layers):
      if layer.is_full:
        continue
      raw_qkv, raw_a, raw_b = gdn_trace[layer_id]
      if len(spans) == 1:
        s, e = spans[0]
        qkv, a, b = raw_qkv[s:e], raw_a[s:e], raw_b[s:e]
      else:
        qkv = torch.cat([raw_qkv[s:e] for s, e in spans], dim=0)
        a   = torch.cat([raw_a[s:e] for s, e in spans], dim=0)
        b   = torch.cat([raw_b[s:e] for s, e in spans], dim=0)
      layer.linear_attn.replay_gdn(qkv, z, a, b, self.cache, gdn)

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

  def _verify(self, list_seq, ctx, logits, extras, draft_probs):
    temp  = self.params.runtime.temperature
    picks = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    commit_spans, replay_ids, replay_spans = [], [], []

    for seq, (start, end) in zip(list_seq, ctx.gdn.spans):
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
        replay_ids.append(seq.gdn)
        replay_spans.append((start, start + keep))

      seq.tokens.append(output[-1])
      self._trim_eos(seq, output)
    return commit_spans, replay_ids, replay_spans

  def _prefill(self, list_seq):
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
    logits = self.decode_graph.run(list_seq)

    for seq in list_seq:
      seq.num_cached_tokens += 1
      seq.num_scheduled_tokens = 0
    self._sample_and_append(list_seq, logits)

  def _spec(self, list_seq):
    temp   = self.params.runtime.temperature
    budget = self.params.runtime.max_tot_tokens - len(list_seq)
    extras, draft_probs = self.drafter.propose(list_seq, budget, temp)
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

    gdn_ids   = [seq.gdn for seq in list_seq if seq.num_scheduled_tokens > 1]
    snap      = self.cache.snapshot_gdn(gdn_ids) if gdn_ids else None
    gdn_index = {gdn_id: i for i, gdn_id in enumerate(gdn_ids)}

    ctx = ForwardContext.build(
      list_seq, self.params, False, self.need_selected_hidden,
    )
    logits, final_hidden, selected_hidden = self.model(
      ctx, self.cache, last_only=False,
    )
    commit_spans, replay_ids, replay_spans = self._verify(
      list_seq, ctx, logits, extras, draft_probs,
    )

    ctx.gdn.spans = commit_spans
    self.drafter.commit(list_seq, final_hidden, selected_hidden, ctx)
    for seq, (start, end) in zip(list_seq, commit_spans):
      seq.num_cached_tokens += end - start
    del logits, final_hidden, selected_hidden, draft_probs

    if replay_ids:
      indices = [gdn_index[gdn_id] for gdn_id in replay_ids]
      self.cache.restore_gdn(
        replay_ids, tuple(s[:, indices] for s in snap),
      )
      self._replay_gdn(replay_ids, replay_spans, ctx.gdn_trace)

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
    return [seq.tokens[seq.num_prompt_tokens :] for seq in list_seq]
