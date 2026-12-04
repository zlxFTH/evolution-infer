import math

import torch

from .. import params
from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.block_manager import BlockManager
from ..model import constant
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

def _auto_num_blocks(device, dtype, block_size, max_num_seqs, utilization):
  """Size the KV pool from the free device memory left after weights."""
  if device.type != "cuda":
    return (params.runtime.max_tokens + block_size - 1) // block_size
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
  budget = int(total * utilization) - (total - free) - gdn_bytes
  return max(1, budget // block_bytes)

class LLMEngine:
  """Run packed batches on the device where the model already resides."""

  def __init__(self, model):
    self.model = model
    weight = next(model.parameters())
    self.device = weight.device
    self.block_size = params.cache.block_size
    seqs = params.scheduler.max_num_seqs
    self.num_kvcache_blocks = _auto_num_blocks(
      self.device, weight.dtype, self.block_size, seqs,
      params.cache.gpu_memory_utilization,
    )
    self.cache = PagedCache(
      self.num_kvcache_blocks, self.block_size, seqs,
      device=self.device, dtype=weight.dtype,
    )
    self.block_manager = BlockManager(
      self.num_kvcache_blocks, self.block_size, seqs,
    )
    self.scheduler = Scheduler(
      seqs, params.scheduler.max_num_batched_tokens,
      self.block_manager,
    )

  def add_request(self, prompt_ids, max_tokens=None) -> Sequence:
    if torch.is_tensor(prompt_ids):
      prompt_ids = prompt_ids.tolist()
    if max_tokens is None:
      max_tokens = params.runtime.max_tokens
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

  @torch.inference_mode()
  def step(self) -> list[Sequence]:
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

  def generate(self, prompts, max_tokens=None) -> list[list[int]]:
    seqs = [self.add_request(ids, max_tokens) for ids in prompts]
    while any(seq.status is not SequenceStatus.FINISHED for seq in seqs):
      self.step()
    return [seq.completion_token_ids for seq in seqs]
