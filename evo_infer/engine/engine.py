import torch

from ..cache.batch import Batch
from ..cache.block_manager import BlockManager, auto_num_blocks, gdn_state_bytes
from ..cache.cache import PagedCache
from .drafter import build_drafter
from .sampling import sample_tokens, verify_draft, verify_greedy
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

class LLMEngine:
  def __init__(self, model, params):
    self.params  = params
    self.model   = model
    self.drafter = build_drafter(model, params)
    if self.drafter is None:
      self.need_selected = False
      block_bytes        = 0
      reserve_bytes      = 0
    else:
      # All drafters share one GDN rollback snapshot.
      self.need_selected = self.drafter.need_selected
      block_bytes        = self.drafter.block_bytes
      reserve_bytes      = gdn_state_bytes(params) + self.drafter.session_bytes

    self.num_kvcache_blocks = auto_num_blocks(
      params, block_bytes, reserve_bytes,
    )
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
    if is_prefill:
      for seq in seqs:
        if seq.num_cached_tokens == 0:
          self.cache.reset_gdn(seq.gdn_id)
    return Batch.from_seqs(seqs, self.params, is_prefill, self.need_selected)

  def _forward(self, batch):
    last_only = batch.is_prefill or self.drafter is None
    return self.model(batch, self.cache, last_only)

  def _replay_gdn(self, gdn_ids, spans, gdn_trace):
    dev    = self.params.runtime.device
    q_lens = [end - start for start, end in spans]
    batch  = Batch.gdn_only(q_lens, gdn_ids, dev)
    m      = self.params.model
    total  = batch.q_offsets[-1]
    z      = torch.zeros(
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
      layer.linear_attn.replay_gdn(qkv, z, a, b, self.cache, batch)

  def _sample(self, logits):
    tokens, _ = sample_tokens(logits, self.params.runtime.temperature)
    return tokens[:, None].tolist()

  def _prefill(self, seqs):
    batch = self._pack(seqs, is_prefill=True)
    logits, hidden, selected = self._forward(batch)
    if self.drafter is not None:
      spans = list(zip(batch.q_offsets, batch.q_offsets[1:]))
      self.drafter.commit(seqs, hidden, selected, spans, batch.kv_slots)
    # The scheduler fills the token budget in order. Only the last
    # request can end this step partway through its prompt.
    if batch.kv_lens[-1] < seqs[-1].num_tokens:
      if len(seqs) == 1:
        return [[]]
      return self._sample(logits[:-1]) + [[]]
    return self._sample(logits)

  def _decode(self, seqs):
    batch = self._pack(seqs, is_prefill=False)
    logits, _, _ = self._forward(batch)
    return self._sample(logits)

  def _spec(self, seqs):
    temp   = self.params.runtime.temperature
    budget = self.params.scheduler.max_batched_tokens - len(seqs)
    extras, draft_probs, _ = self.drafter.propose(
      seqs, budget, self.block_manager, temp,
    )
    gdn_ids   = [seq.gdn_id for seq in seqs if seq.num_scheduled_tokens > 1]
    snap      = self.cache.snapshot_gdn(gdn_ids) if gdn_ids else None
    gdn_index = {gdn_id: i for i, gdn_id in enumerate(gdn_ids)}
    batch = self._pack(seqs, is_prefill=False)
    logits, hidden, selected = self._forward(batch)
    picks = logits.argmax(dim=-1).tolist() if temp == 0.0 else None
    outputs, replay_ids, replay_spans, commit_spans = [], [], [], []
    for i, seq in enumerate(seqs):
      start, end = batch.q_offsets[i:i + 2]
      extra      = extras.get(seq.seq_id, ())
      if picks is not None:
        output, accepted = verify_greedy(picks[start:end], extra)
      else:
        output, accepted = verify_draft(
          logits[start:end], extra, draft_probs.get(seq.seq_id), temp,
        )
      outputs.append(output)
      keep = accepted + 1
      seq.num_scheduled_tokens = keep
      commit_spans.append((start, start + keep))
      if accepted < len(extra):
        del seq.token_ids[seq.num_cached_tokens + keep:]
        replay_ids.append(seq.gdn_id)
        replay_spans.append((start, start + keep))
    self.drafter.commit(seqs, hidden, selected, commit_spans, batch.kv_slots)
    del logits, hidden, selected, draft_probs
    if replay_ids:
      indices = [gdn_index[gdn_id] for gdn_id in replay_ids]
      self.cache.restore_gdn(
        replay_ids, tuple(s[:, indices] for s in snap),
      )
      self._replay_gdn(replay_ids, replay_spans, batch.gdn_trace)
    return outputs

  @torch.inference_mode()
  def step(self):
    seqs, is_prefill = self.scheduler.schedule()
    if self.drafter is not None:
      self.drafter.prune({seq.seq_id for seq in self.scheduler.running})
    if not seqs:
      assert self.scheduler.is_finished()
      return []
    if is_prefill:
      outputs = self._prefill(seqs)
    elif self.drafter is None:
      outputs = self._decode(seqs)
    else:
      outputs = self._spec(seqs)
    self.scheduler.postprocess(seqs, outputs, is_prefill)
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
