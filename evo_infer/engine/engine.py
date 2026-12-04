import math

import torch

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.block_manager import BlockManager
from ..dspark.verify import verify_draft
from ..model import constant
from ..params import Params
from .drafter import CopyDrafter, DSparkDrafter
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

def _auto_num_blocks(device, dtype, cfg: Params) -> int:
  """Size the KV pool from the free device memory left after weights."""
  block_size = cfg.cache.block_size
  max_num_seqs = cfg.scheduler.max_num_seqs
  if device.type != "cuda":
    return (cfg.runtime.max_tokens + block_size - 1) // block_size
  free, total = torch.cuda.mem_get_info(device)
  layers = range(constant.num_hidden_layers)
  num_full = sum(1 for i in layers if i % constant.block == 3)
  num_gdn = constant.num_hidden_layers - num_full
  gdn_bytes = num_gdn * max_num_seqs * (
    math.prod(constant.conv_shape) * dtype.itemsize
    + math.prod(constant.recur_shape) * 4
  )
  block_bytes = (
    2 * num_full * block_size * math.prod(constant.kv_shape)
    * dtype.itemsize
  )
  budget = (
    int(total * cfg.cache.gpu_memory_utilization)
    - (total - free) - gdn_bytes
  )
  return max(1, budget // block_bytes)

class LLMEngine:
  """Run packed batches on the device where the model already resides."""

  def __init__(
    self, model, cfg: Params | None = None, *, copy=None, dspark=None,
    conf_scheduler=None,
  ):
    self.params = cfg or Params()
    self.model = model
    weight = next(model.parameters())
    self.device = weight.device
    self.block_size = self.params.cache.block_size
    seqs = self.params.scheduler.max_num_seqs
    self.num_kvcache_blocks = _auto_num_blocks(
      self.device, weight.dtype, self.params,
    )
    self.cache = PagedCache(
      self.num_kvcache_blocks, self.block_size, seqs,
      device=self.device, dtype=weight.dtype,
    )
    self.block_manager = BlockManager(
      self.num_kvcache_blocks, self.block_size, seqs,
    )
    self.scheduler = Scheduler(
      seqs, self.params.scheduler.max_num_batched_tokens,
      self.block_manager,
    )
    self.copy_drafter = CopyDrafter(copy) if copy is not None else None
    self.dspark_drafter = (
      DSparkDrafter(dspark, conf_scheduler) if dspark is not None else None
    )
    self.drafters = tuple(
      d for d in (self.copy_drafter, self.dspark_drafter) if d is not None
    )

  def add_request(self, prompt_ids, max_tokens=None) -> Sequence:
    if torch.is_tensor(prompt_ids):
      prompt_ids = prompt_ids.tolist()
    if max_tokens is None:
      max_tokens = self.params.runtime.max_tokens
    seq = Sequence(prompt_ids, max_tokens)
    if max_tokens <= 0:
      seq.status = SequenceStatus.FINISHED
      return seq
    if not seq.num_tokens:
      raise ValueError("prompt_ids must not be empty")
    if seq.num_blocks(self.block_size) > self.num_kvcache_blocks:
      raise ValueError("prompt does not fit in the KV cache")
    self.scheduler.add(seq)
    return seq

  def _pack(self, seqs: list[Sequence], is_prefill: bool):
    input_ids, positions, slots = [], [], []
    offsets, lengths, contexts = [0], [], []
    for seq in seqs:
      start = seq.num_cached_tokens
      length = seq.num_scheduled_tokens
      end = start + length
      if start == 0:
        self.cache.reset_gdn_slot(seq.gdn_slot)
      input_ids.extend(seq.token_ids[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, self.block_size)
        slots.append(seq.block_table[page] * self.block_size + offset)
      offsets.append(len(input_ids))
      lengths.append(length)
      contexts.append(end)

    def tensor(ids):
      return torch.tensor(ids, dtype=torch.long, device=self.device)

    ctx = BatchContext(
      is_prefill, offsets, lengths, contexts, tensor(slots),
      [seq.block_table for seq in seqs], [seq.gdn_slot for seq in seqs],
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
    extras = {}
    budget = self.scheduler.max_num_batched_tokens - len(seqs)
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
          self.device,
        )
        extras.update(ds_extras)
    slots = [seq.gdn_slot for seq in seqs if seq.num_scheduled_tokens > 1]
    snap = self.cache.snapshot_gdn(slots) if slots else None
    slot_index = {slot: i for i, slot in enumerate(slots)}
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
      replay_slots = [seq.gdn_slot for seq in replay]
      indices = [slot_index[slot] for slot in replay_slots]
      self.cache.restore_gdn(
        replay_slots, tuple(s[:, indices] for s in snap),
      )
      _, hidden, by_layer, offsets = self._forward(replay, False, 1)
      for seq, end in zip(replay, offsets[1:]):
        start = end - seq.num_scheduled_tokens
        self._commit_drafters(seq, hidden, by_layer, start, end)
    self._commit(seqs, emitted)

  def _commit(self, seqs, emitted):
    final_tokens = []
    for seq, output in zip(seqs, emitted):
      # The accepted prefix is already in token_ids. Stop at the first EOS,
      # which may be in that prefix rather than the correction/bonus token.
      for i, tok in enumerate(output):
        if tok == constant.eos_token_id:
          del seq.token_ids[seq.num_cached_tokens + 1 + i:]
          break
      final_tokens.append(tok)
    self.scheduler.postprocess(seqs, final_tokens, False)
    for seq in seqs:
      # A rejected suffix can have occupied entirely unused KV pages.
      keep = (seq.num_cached_tokens + self.block_size - 1) // self.block_size
      self.block_manager.free_block_ids.extend(seq.block_table[keep:])
      del seq.block_table[keep:]

  def _ar_step(self) -> list[Sequence]:
    seqs, is_prefill = self.scheduler.schedule()
    if not seqs:
      if not self.scheduler.is_finished():
        raise RuntimeError("cannot extend a sequence: KV cache is too small")
      return []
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
    return [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]

  @torch.inference_mode()
  def step(self) -> list[Sequence]:
    if not self.drafters:
      return self._ar_step()
    seqs, is_prefill = self.scheduler.schedule()
    running = {seq.seq_id for seq in self.scheduler.running}
    for drafter in self.drafters:
      drafter.prune(running)
    if not seqs:
      if not self.scheduler.is_finished():
        raise RuntimeError("cannot extend a sequence: KV cache is too small")
      return []
    if is_prefill:
      self._prefill(seqs)
    else:
      self._decode(seqs)
    finished = [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]
    for seq in finished:
      for drafter in self.drafters:
        drafter.drop(seq.seq_id)
    return finished

  def generate(self, prompts, max_tokens=None) -> list[list[int]]:
    seqs = [self.add_request(ids, max_tokens) for ids in prompts]
    while any(seq.status is not SequenceStatus.FINISHED for seq in seqs):
      self.step()
    return [seq.completion_token_ids for seq in seqs]
