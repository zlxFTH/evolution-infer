import torch

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.block_manager import BlockManager, auto_num_blocks
from ..dspark.verify import verify_draft
from ..params import Params
from .drafter import CopyDrafter, DSparkDrafter
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

class LLMEngine:
  def __init__(self, model, params=None, copy=None, dspark=None):
    self.params = params or Params()
    self.model = model
    self.num_kvcache_blocks = auto_num_blocks(self.params)
    self.cache = PagedCache(self.num_kvcache_blocks, self.params)
    self.block_manager = BlockManager(
      self.num_kvcache_blocks, self.params,
    )
    self.scheduler = Scheduler(self.params, self.block_manager)
    self.copy_drafter = CopyDrafter(copy) if copy is not None else None
    self.dspark_drafter = (
      DSparkDrafter(dspark) if dspark is not None else None
    )
    self.drafters = tuple(
      d for d in (self.copy_drafter, self.dspark_drafter) if d is not None
    )

  def add_request(self, prompt_ids, max_gen_tokens=None) -> Sequence:
    if torch.is_tensor(prompt_ids):
      prompt_ids = prompt_ids.tolist()
    if max_gen_tokens is None:
      max_gen_tokens = self.params.runtime.max_gen_tokens
    max_gen_tokens = min(
      max_gen_tokens,
      max(0, self.params.runtime.max_tot_tokens - len(prompt_ids)),
    )
    seq = Sequence(prompt_ids, max_gen_tokens, self.params)
    if max_gen_tokens <= 0:
      seq.status = SequenceStatus.FINISHED
      return seq
    if not seq.num_tokens:
      raise ValueError("prompt_ids must not be empty")
    if seq.num_blocks > self.num_kvcache_blocks:
      raise ValueError("prompt does not fit in the KV cache")
    self.scheduler.add(seq)
    return seq

  def _pack(self, seqs: list[Sequence], is_prefill: bool):
    input_ids, positions, slots = [], [], []
    offsets, lengths, contexts = [0], [], []
    block_size = self.params.cache.block_size
    for seq in seqs:
      start = seq.num_cached_tokens
      length = seq.num_scheduled_tokens
      end = start + length
      if start == 0:
        self.cache.reset_gdn(seq.gdn_id)
      input_ids.extend(seq.token_ids[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        slots.append(seq.block_table[page] * block_size + offset)
      offsets.append(len(input_ids))
      lengths.append(length)
      contexts.append(end)

    def tensor(ids):
      return torch.tensor(
        ids, dtype=torch.long, device=self.params.runtime.device,
      )

    ctx = BatchContext(
      is_prefill, offsets, lengths, contexts, tensor(slots),
      [seq.block_table for seq in seqs], [seq.gdn_id for seq in seqs],
    )
    return tensor(positions), tensor(input_ids), ctx

  def _commit_drafters(self, seq, hidden, by_layer, start, end):
    for drafter in self.drafters:
      drafter.commit(seq, hidden, by_layer, start, end)

  def _forward(self, seqs, is_prefill, logits_to_keep):
    layers = tuple(
      dict.fromkeys(i for d in self.drafters for i in d.hidden_layers)
    )
    need_hidden = any(d.need_final_hidden for d in self.drafters)
    positions, ids, ctx = self._pack(seqs, is_prefill)
    out = self.model(
      positions, ids, self.cache, batch_ctx=ctx,
      logits_to_keep=logits_to_keep, hidden_layers=layers,
      return_hidden=need_hidden,
    )
    if not layers:
      logits, hidden = out
      return logits, hidden, {}, ctx.cu_seqlens_q
    if need_hidden:
      logits, hidden, selected = out
    else:
      logits, selected = out
      hidden = None
    return logits, hidden, dict(zip(layers, selected)), ctx.cu_seqlens_q

  def _prefill(self, seqs):
    logits, hidden, by_layer, offsets = self._forward(seqs, True, 1)
    tokens = []
    for i, seq in enumerate(seqs):
      start, end = offsets[i:i + 2]
      self._commit_drafters(seq, hidden, by_layer, start, end)
      done = seq.num_cached_tokens + seq.num_scheduled_tokens
      tokens.append(
        logits[i].argmax().item() if done == seq.num_tokens else None,
      )
    self.scheduler.postprocess(seqs, tokens, True)

  def _decode(self, seqs):
    extras = self._propose(seqs)
    gdn_ids = [seq.gdn_id for seq in seqs if seq.num_scheduled_tokens > 1]
    snap = self.cache.snapshot_gdn(gdn_ids) if gdn_ids else None
    gdn_index = {gdn_id: i for i, gdn_id in enumerate(gdn_ids)}
    logits, hidden, by_layer, offsets = self._forward(seqs, False, 0)
    emitted, replay = [], []
    for i, seq in enumerate(seqs):
      start, end = offsets[i:i + 2]
      extra = extras.get(seq.seq_id, ())
      output, accepted = verify_draft(logits[start:end], extra)
      emitted.append(output)
      seq.num_scheduled_tokens = accepted + 1
      if accepted == len(extra):
        self._commit_drafters(
          seq, hidden, by_layer, start, start + accepted + 1,
        )
      else:
        del seq.token_ids[seq.num_cached_tokens + accepted + 1:]
        replay.append(seq)
    # Release verification logits before projecting the replay batch.
    del logits, hidden, by_layer
    if replay:
      replay_ids = [seq.gdn_id for seq in replay]
      indices = [gdn_index[gdn_id] for gdn_id in replay_ids]
      self.cache.restore_gdn(
        replay_ids, tuple(s[:, indices] for s in snap),
      )
      _, hidden, by_layer, offsets = self._forward(replay, False, 1)
      for seq, end in zip(replay, offsets[1:]):
        start = end - seq.num_scheduled_tokens
        self._commit_drafters(seq, hidden, by_layer, start, end)
    self._commit(seqs, emitted)

  def _propose(self, seqs):
    extras = {}
    budget = self.params.scheduler.max_num_batched_tokens - len(seqs)
    if self.copy_drafter:
      copy_extras, budget = self.copy_drafter.propose(
        seqs, budget, self.block_manager,
      )
      extras.update(copy_extras)
    if self.dspark_drafter:
      fallback = [s for s in seqs if s.seq_id not in extras]
      if fallback:
        ds_extras, budget = self.dspark_drafter.propose(
          fallback, self.model.lm_head, budget, self.block_manager,
          self.params.runtime.device,
        )
        extras.update(ds_extras)
    return extras

  def _commit(self, seqs, emitted):
    final_tokens = []
    for seq, output in zip(seqs, emitted):
      # The accepted prefix is already in token_ids. Stop at the first EOS,
      # which may be in that prefix rather than the correction/bonus token.
      for i, tok in enumerate(output):
        if tok == self.params.model.eos_token_id:
          del seq.token_ids[seq.num_cached_tokens + 1 + i:]
          break
      final_tokens.append(tok)
    self.scheduler.postprocess(seqs, final_tokens, False)
    for seq in seqs:
      # A rejected suffix can have occupied entirely unused KV pages.
      block_size = self.params.cache.block_size
      keep = (seq.num_cached_tokens + block_size - 1) // block_size
      self.block_manager.free_block_ids.extend(seq.block_table[keep:])
      del seq.block_table[keep:]

  @torch.inference_mode()
  def step(self) -> list[Sequence]:
    seqs, is_prefill = self.scheduler.schedule()
    if self.drafters:
      running = {seq.seq_id for seq in self.scheduler.running}
      for drafter in self.drafters:
        drafter.prune(running)
    if not seqs:
      if not self.scheduler.is_finished():
        raise RuntimeError("cannot extend a sequence: KV cache is too small")
      return []
    if not self.drafters:
      positions, input_ids, ctx = self._pack(seqs, is_prefill)
      logits = self.model(
        positions, input_ids, self.cache, batch_ctx=ctx, logits_to_keep=1,
      )
      # Intermediate prefill chunks do not emit tokens.
      tokens = [
        logits[i].argmax().item() if end == seq.num_tokens else None
        for i, (seq, end) in enumerate(zip(seqs, ctx.context_lens))
      ]
      self.scheduler.postprocess(seqs, tokens, is_prefill)
    elif is_prefill:
      self._prefill(seqs)
    else:
      self._decode(seqs)
    finished = [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]
    for seq in finished:
      for drafter in self.drafters:
        drafter.drop(seq.seq_id)
    return finished

  def generate(self, prompts, max_gen_tokens=None) -> list[list[int]]:
    seqs = [self.add_request(ids, max_gen_tokens) for ids in prompts]
    while any(seq.status is not SequenceStatus.FINISHED for seq in seqs):
      self.step()
    return [seq.gen_token_ids for seq in seqs]
