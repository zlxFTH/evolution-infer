import torch

from ..cache.block_manager import BlockManager, auto_num_blocks
from ..cache.cache import BatchContext, PagedCache
from .drafter import build_drafter
from .sampling import sample_token, verify_draft, verify_greedy
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

class LLMEngine:
  def __init__(self, model, params):
    self.params             = params
    self.model              = model
    self.mode               = params.spec.mode
    self.drafter            = build_drafter(model, params)
    self.need_selected      = self.mode not in ('none', 'ngram', 'copygen')
    self.num_kvcache_blocks = auto_num_blocks(params)
    self.cache              = PagedCache(self.num_kvcache_blocks, params)
    if self.drafter is not None:
      self.drafter.init_cache(self.num_kvcache_blocks)
    self.block_manager      = BlockManager(self.num_kvcache_blocks, params)
    self.scheduler          = Scheduler(params, self.block_manager)

  def add_request(self, prompt_ids, max_gen_tokens):
    if torch.is_tensor(prompt_ids):
      prompt_ids = prompt_ids.tolist()
    max_gen_tokens = min(
      max_gen_tokens,
      max(0, self.params.runtime.max_tot_tokens - len(prompt_ids)),
    )
    seq = Sequence(prompt_ids, max_gen_tokens, self.params)
    if max_gen_tokens <= 0:
      seq.status = SequenceStatus.FINISHED
      return seq
    assert seq.num_tokens
    assert seq.num_blocks <= self.num_kvcache_blocks
    self.scheduler.add(seq)
    return seq

  def _pack(self, seqs, is_prefill):
    input_ids, positions, kv_slots = [], [], []
    q_offsets, q_lens, kv_lens     = [0], [], []
    block_size = self.params.cache.block_size
    for seq in seqs:
      start  = seq.num_cached_tokens
      length = seq.num_scheduled_tokens
      end    = start + length
      if start == 0:
        self.cache.reset_gdn(seq.gdn_id)
      input_ids.extend(seq.token_ids[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[page] * block_size + offset)
      q_offsets.append(len(input_ids))
      q_lens.append(length)
      kv_lens.append(end)

    def tensor(ids, dtype):
      return torch.tensor(
        ids, dtype=dtype, device=self.params.runtime.device,
      )

    gdn_ids = [seq.gdn_id for seq in seqs]
    ctx = BatchContext(
      is_prefill, q_offsets, q_lens, kv_lens, tensor(kv_slots, torch.long),
      [seq.block_table for seq in seqs], gdn_ids,
      tensor(q_offsets, torch.int32), tensor(gdn_ids, torch.int32),
      max(q_lens),
    )
    return tensor(positions, torch.long), tensor(input_ids, torch.long), ctx

  def _forward(self, seqs, is_prefill, last_only, trace_gdn):
    positions, ids, ctx = self._pack(seqs, is_prefill)
    ctx.need_selected   = self.need_selected
    if trace_gdn:
      ctx.gdn_trace = [None] * self.params.model.num_layers
    logits, hidden, selected = self.model(
      positions, ids, self.cache, last_only, ctx,
    )
    return logits, hidden, selected, ctx

  def _replay_gdn(self, replay, spans, gdn_trace):
    dev       = self.params.runtime.device
    q_offsets = [0]
    q_lens    = []
    for s, e in spans:
      q_lens.append(e - s)
      q_offsets.append(q_offsets[-1] + e - s)
    gdn_ids = [seq.gdn_id for seq in replay]
    empty   = torch.empty(0, dtype=torch.long, device=dev)
    ctx     = BatchContext(
      False, q_offsets, q_lens, q_lens, empty, [], gdn_ids,
      torch.tensor(q_offsets, dtype=torch.int32, device=dev),
      torch.tensor(gdn_ids, dtype=torch.int32, device=dev),
      max(q_lens),
    )
    m     = self.params.model
    total = q_offsets[-1]
    z     = torch.zeros(
      (total, m.v_dim), dtype=self.params.runtime.dtype, device=dev,
    )
    for layer_id, layer in enumerate(self.model.model.layers):
      if layer.is_full:
        continue
      raw_qkv, raw_a, raw_b = gdn_trace[layer_id]
      if len(spans) == 1:
        s, e = spans[0]
        qkv, a, b = raw_qkv[s : e], raw_a[s : e], raw_b[s : e]
      else:
        qkv = torch.cat([raw_qkv[s : e] for s, e in spans], dim=0)
        a   = torch.cat([raw_a[s : e] for s, e in spans], dim=0)
        b   = torch.cat([raw_b[s : e] for s, e in spans], dim=0)
      layer.linear_attn.replay_gdn(qkv, z, a, b, self.cache, ctx)

  def _prefill(self, seqs):
    logits, hidden, selected, ctx = self._forward(seqs, True, True, False)
    if self.drafter is not None:
      spans = list(zip(ctx.q_offsets, ctx.q_offsets[1:]))
      self.drafter.commit(seqs, hidden, selected, spans, ctx.kv_slots)
    temp   = self.params.runtime.temperature
    picks  = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    tokens = []
    for i, seq in enumerate(seqs):
      if ctx.kv_lens[i] < seq.num_tokens:
        tokens.append(None)
      elif picks is not None:
        tokens.append(picks[i])
      else:
        tokens.append(sample_token(logits[i], temp))
    self.scheduler.postprocess(seqs, tokens, True)

  def _decode(self, seqs):
    temp = self.params.runtime.temperature
    extras, draft_probs = self._propose(seqs)
    gdn_ids   = [seq.gdn_id for seq in seqs if seq.num_scheduled_tokens > 1]
    snap      = self.cache.snapshot_gdn(gdn_ids) if gdn_ids else None
    gdn_index = {gdn_id: i for i, gdn_id in enumerate(gdn_ids)}
    logits, hidden, selected, ctx = self._forward(
      seqs, False, self.drafter is None, bool(gdn_ids),
    )
    picks = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    emitted, replay, replay_spans, commit_spans = [], [], [], []
    for i, seq in enumerate(seqs):
      start, end = ctx.q_offsets[i:i + 2]
      extra      = extras.get(seq.seq_id, ())
      if picks is not None:
        output, accepted = verify_greedy(picks[start:end], extra)
      else:
        output, accepted = verify_draft(
          logits[start:end], extra, draft_probs.get(seq.seq_id), temp,
        )
      emitted.append(output)
      keep = accepted + 1
      seq.num_scheduled_tokens = keep
      commit_spans.append((start, start + keep))
      if accepted < len(extra):
        del seq.token_ids[seq.num_cached_tokens + keep:]
        replay.append(seq)
        replay_spans.append((start, start + keep))
    if self.drafter is not None:
      self.drafter.commit(seqs, hidden, selected, commit_spans, ctx.kv_slots)
    del logits, hidden, selected, draft_probs
    if replay:
      replay_ids = [seq.gdn_id for seq in replay]
      indices    = [gdn_index[gdn_id] for gdn_id in replay_ids]
      self.cache.restore_gdn(
        replay_ids, tuple(s[:, indices] for s in snap),
      )
      self._replay_gdn(replay, replay_spans, ctx.gdn_trace)
    self._commit(seqs, emitted)

  def _propose(self, seqs):
    if self.drafter is None:
      return {}, {}
    budget = self.params.scheduler.max_batched_tokens - len(seqs)
    extras, draft_probs, _ = self.drafter.propose(
      seqs, budget, self.block_manager, self.params.runtime.temperature,
    )
    return extras, draft_probs

  def _commit(self, seqs, emitted):
    final_tokens = []
    for seq, output in zip(seqs, emitted):
      # The accepted prefix is already in token_ids. Stop at the first EOS,
      # which may be in that prefix rather than the correction/bonus token.
      for i, tok in enumerate(output):
        if self.params.model.is_eos(tok):
          del seq.token_ids[seq.num_cached_tokens + 1 + i:]
          break
      final_tokens.append(tok)
    self.scheduler.postprocess(seqs, final_tokens, False)
    for seq in seqs:
      # A rejected suffix can have occupied entirely unused KV pages.
      self.block_manager.rollback(
        seq, seq.num_tokens - seq.num_cached_tokens,
      )

  @torch.inference_mode()
  def step(self):
    seqs, is_prefill = self.scheduler.schedule()
    if self.drafter is not None:
      self.drafter.prune({seq.seq_id for seq in self.scheduler.running})
    if not seqs:
      assert self.scheduler.is_finished()
      return []
    if is_prefill:
      self._prefill(seqs)
    else:
      self._decode(seqs)
    finished = [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]
    if self.drafter is not None:
      for seq in finished:
        self.drafter.drop(seq.seq_id)
    return finished

  def generate(self, prompts, max_gen_tokens):
    seqs = [self.add_request(ids, max_gen_tokens) for ids in prompts]
    while any(seq.status is not SequenceStatus.FINISHED for seq in seqs):
      self.step()
    return [seq.gen_token_ids for seq in seqs]
