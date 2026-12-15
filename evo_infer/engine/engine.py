import torch

from ..cache.batch import Batch, GDNBatch
from ..cache.block_manager import BlockManager, auto_num_blocks, calc_gdn_bytes
from ..cache.cache import PagedCache
from .drafter import build_drafter
from .sampling import sample_tokens, verify_draft, verify_greedy
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

class LLMEngine:
  def __init__(self, model, params):
    self.model   = model
    self.params  = params
    self.drafter = build_drafter(model, params)
    if self.drafter is None:
      self.need_selected = False
      block_bytes        = 0
      reserve_bytes      = 0
    else:
      self.need_selected = self.drafter.need_selected
      block_bytes        = self.drafter.block_bytes
      reserve_bytes      = calc_gdn_bytes(params) + self.drafter.session_bytes

    self.num_kvcache_blocks = auto_num_blocks(
      params, block_bytes, reserve_bytes,
    )
    self.cache              = PagedCache(self.num_kvcache_blocks, params)
    if self.drafter is not None:
      self.drafter.init_cache(self.num_kvcache_blocks)
    self.block_manager      = BlockManager(self.num_kvcache_blocks, params)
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

  def _pack(self, seqs, is_prefill):
    if is_prefill:
      for seq in seqs:
        if seq.num_cached_tokens == 0:
          self.cache.reset_gdn(seq.gdn)
    return Batch.build(seqs, self.params, is_prefill, self.need_selected)

  def _forward(self, batch):
    last_only = batch.is_prefill or self.drafter is None
    return self.model(batch, self.cache, last_only)

  def _replay_gdn(self, gdn_ids, spans, gdn_trace):
    dev    = self.params.runtime.device
    q_lens = [end - start for start, end in spans]
    gdn    = GDNBatch.build(q_lens, gdn_ids, dev)
    m      = self.params.model
    z      = torch.zeros(
      (sum(q_lens), m.v_dim), dtype=self.params.runtime.dtype, device=dev,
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

  def _sample_and_append(self, seqs, logits):
    if not seqs:
      return
    tokens, _ = sample_tokens(logits, self.params.runtime.temperature)
    for seq, token in zip(seqs, tokens.tolist()):
      seq.tokens.append(token)
      if self.params.model.is_eos(token):
        seq.status = SequenceStatus.DONE

  def _trim_eos(self, seq, output):
    for i, token in enumerate(output):
      if self.params.model.is_eos(token):
        del seq.tokens[seq.num_tokens - len(output) + i + 1:]
        seq.status = SequenceStatus.DONE
        return

  def _verify(self, seqs, batch, logits, extras, draft_probs):
    temp  = self.params.runtime.temperature
    picks = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    commit_spans, replay_ids, replay_spans = [], [], []

    for seq, (start, end) in zip(seqs, batch.gdn.spans):
      extra = extras.get(seq.id, ())
      if picks is not None:
        output, accepted = verify_greedy(picks[start:end], extra)
      else:
        output, accepted = verify_draft(
          logits[start:end], extra, draft_probs.get(seq.id), temp,
        )

      keep = accepted + 1
      seq.num_cached_tokens += keep
      seq.num_scheduled_tokens = 0
      commit_spans.append((start, start + keep))

      if accepted < len(extra):
        del seq.tokens[seq.num_cached_tokens:]
        self.block_manager.sync(seq)
        replay_ids.append(seq.gdn)
        replay_spans.append((start, start + keep))

      # Accepted drafts are already in seq.tokens; only the last is new.
      seq.tokens.append(output[-1])
      self._trim_eos(seq, output)
    return commit_spans, replay_ids, replay_spans

  def _prefill(self, seqs):
    batch = self._pack(seqs, is_prefill=True)
    logits, hidden, selected = self._forward(batch)

    if self.drafter is not None:
      self.drafter.commit(
        seqs, hidden, selected, batch.gdn.spans, batch.positions,
        batch.kv_slots,
      )

    for seq in seqs:
      seq.num_cached_tokens += seq.num_scheduled_tokens
      seq.num_scheduled_tokens = 0

    partial = seqs[-1].num_cached_tokens < seqs[-1].num_tokens
    ready   = seqs[:-1] if partial else seqs
    self._sample_and_append(ready, logits[:len(ready)])

  def _decode(self, seqs):
    batch = self._pack(seqs, is_prefill=False)
    logits, _, _ = self._forward(batch)

    for seq in seqs:
      seq.num_cached_tokens += 1
      seq.num_scheduled_tokens = 0
    self._sample_and_append(seqs, logits)

  def _spec(self, seqs):
    temp   = self.params.runtime.temperature
    budget = self.params.scheduler.max_batched_tokens - len(seqs)
    extras, draft_probs, _ = self.drafter.propose(
      seqs, budget, self.block_manager, temp,
    )

    gdn_ids   = [seq.gdn for seq in seqs if seq.num_scheduled_tokens > 1]
    snap      = self.cache.snapshot_gdn(gdn_ids) if gdn_ids else None
    gdn_index = {gdn_id: i for i, gdn_id in enumerate(gdn_ids)}

    batch = self._pack(seqs, is_prefill=False)
    logits, hidden, selected = self._forward(batch)
    commit_spans, replay_ids, replay_spans = self._verify(
      seqs, batch, logits, extras, draft_probs,
    )

    self.drafter.commit(
      seqs, hidden, selected, commit_spans, batch.positions, batch.kv_slots,
    )
    del logits, hidden, selected, draft_probs

    if replay_ids:
      indices = [gdn_index[gdn_id] for gdn_id in replay_ids]
      self.cache.restore_gdn(
        replay_ids, tuple(s[:, indices] for s in snap),
      )
      self._replay_gdn(replay_ids, replay_spans, batch.gdn_trace)

  @torch.inference_mode()
  def step(self):
    seqs, is_prefill = self.scheduler.schedule()
    if is_prefill:
      self._prefill(seqs)
    elif self.drafter is None:
      self._decode(seqs)
    else:
      self._spec(seqs)
    done = self.scheduler.upd_status(seqs)
    if self.drafter is not None:
      for seq in done:
        self.drafter.drop(seq.id)
    return done

  def generate(self, batch_tokens, max_gen_tokens):
    seqs = [self.gen_seq(tokens, max_gen_tokens) for tokens in batch_tokens]
    while any(seq.status is not SequenceStatus.DONE for seq in seqs):
      self.step()
    return [seq.gen_tokens for seq in seqs]
