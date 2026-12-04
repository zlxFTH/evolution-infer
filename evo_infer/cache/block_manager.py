import math
from collections import deque

import torch

from ..engine.sequence import Sequence
from ..model import constant
from ..params import Params

def auto_num_blocks(params: Params) -> int:
  device = torch.device(params.runtime.device)
  dtype = params.runtime.dtype
  block_size = params.cache.block_size
  if device.type != "cuda":
    return (params.runtime.max_tokens + block_size - 1) // block_size
  free, total = torch.cuda.mem_get_info(device)
  layers = range(constant.num_hidden_layers)
  num_full = sum(1 for i in layers if i % constant.block == 3)
  num_gdn = constant.num_hidden_layers - num_full
  gdn_bytes = num_gdn * params.scheduler.max_num_seqs * (
    math.prod(constant.conv_shape) * dtype.itemsize
    + math.prod(constant.recur_shape) * 4
  )
  block_bytes = (
    2 * num_full * block_size * math.prod(constant.kv_shape)
    * dtype.itemsize
  )
  budget = (
    int(total * params.cache.gpu_memory_utilization)
    - (total - free) - gdn_bytes
  )
  return max(1, budget // block_bytes)

class BlockManager:
  def __init__(self, num_blocks: int, params: Params):
    self.params = params
    self.free_block_ids: deque[int] = deque(range(num_blocks))
    self.free_gdn_slots: deque[int] = deque(
      range(self.params.scheduler.max_num_seqs),
    )

  def can_allocate(self, seq: Sequence) -> bool:
    return (
      bool(self.free_gdn_slots)
      and len(self.free_block_ids)
      >= seq.num_blocks(self.params.cache.block_size)
    )

  def allocate(self, seq: Sequence):
    seq.gdn_slot = self.free_gdn_slots.popleft()
    self.may_append(seq, 0)

  def _blocks_to_append(self, seq: Sequence, num_tokens: int) -> int:
    block_size = self.params.cache.block_size
    end = seq.num_tokens + num_tokens
    return (end + block_size - 1) // block_size - len(seq.block_table)

  def can_append(self, seq: Sequence, num_tokens: int = 1) -> bool:
    return len(self.free_block_ids) >= self._blocks_to_append(seq, num_tokens)

  def may_append(self, seq: Sequence, num_tokens: int = 1):
    for _ in range(self._blocks_to_append(seq, num_tokens)):
      seq.block_table.append(self.free_block_ids.popleft())

  def deallocate(self, seq: Sequence):
    self.free_block_ids.extend(seq.block_table)
    self.free_gdn_slots.append(seq.gdn_slot)
    seq.block_table.clear()
    seq.gdn_slot = -1
    seq.num_cached_tokens = 0
