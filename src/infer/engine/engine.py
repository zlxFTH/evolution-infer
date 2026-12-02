from dataclasses import dataclass

import torch

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.block_manager import BlockManager
from ..decode.sampling import SamplingParams
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

@dataclass(slots=True)
class EngineConfig:
  max_num_seqs: int = 16
  max_num_batched_tokens: int = 4096
  num_kvcache_blocks: int = 64
  block_size: int = 256

class LLMEngine:
  """Run packed batches on the device where the model already resides."""

  def __init__(
    self, model, config: EngineConfig, eos_token_id=None, device="cuda",
  ):
    if min(
      config.max_num_seqs, config.max_num_batched_tokens,
      config.num_kvcache_blocks, config.block_size,
    ) <= 0:
      raise ValueError("EngineConfig limits must be positive")
    self.model = model
    self.device = torch.device(device)
    self.eos_token_ids = (
      {eos_token_id} if isinstance(eos_token_id, int)
      else set(eos_token_id or ())
    )
    self.block_size = config.block_size
    self.num_kvcache_blocks = config.num_kvcache_blocks
    self.cache = PagedCache(
      config.num_kvcache_blocks, config.block_size, config.max_num_seqs,
      device=self.device, dtype=next(model.parameters()).dtype,
    )
    self.block_manager = BlockManager(
      config.num_kvcache_blocks, config.block_size, config.max_num_seqs,
    )
    self.scheduler = Scheduler(
      config.max_num_seqs, config.max_num_batched_tokens, self.block_manager,
    )

  def add_request(self, prompt_ids, sampling=None, max_tokens=256) -> Sequence:
    if torch.is_tensor(prompt_ids):
      prompt_ids = prompt_ids.tolist()
    seq = Sequence(
      prompt_ids, sampling or SamplingParams(), max_tokens, self.eos_token_ids,
    )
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
    # Intermediate prefill chunks must not consume an RNG draw.
    tokens = [
      seq.sampling.sample(logits[i]) if end == seq.num_tokens else None
      for i, (seq, end) in enumerate(zip(seqs, ctx.context_lens))
    ]
    self.scheduler.postprocess(seqs, tokens, is_prefill)
    return [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]

  def generate(self, prompts, sampling=None, max_tokens=256) -> list[list[int]]:
    """Pass per-request generators for independent sampling streams."""
    if sampling is None or isinstance(sampling, SamplingParams):
      sampling = [sampling] * len(prompts)
    if len(sampling) != len(prompts):
      raise ValueError("sampling must contain one entry per prompt")
    seqs = [
      self.add_request(ids, params, max_tokens)
      for ids, params in zip(prompts, sampling)
    ]
    while any(seq.status is not SequenceStatus.FINISHED for seq in seqs):
      self.step()
    return [seq.completion_token_ids for seq in seqs]
