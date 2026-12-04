import math
from collections import deque

import torch

from ..engine.sequence import Sequence
from ..params import Params

def auto_num_blocks(params: Params) -> int:
  device     = params.runtime.device
  dtype      = params.runtime.dtype
  block_size = params.cache.block_size
  m          = params.model

  assert device.type == "cuda"

  free, total = torch.cuda.mem_get_info(device)
  num_full = m.num_hidden_layers // m.block
  num_gdn  = m.num_hidden_layers - num_full

  gdn_bytes = num_gdn * params.scheduler.max_num_seqs * (
    math.prod(m.conv_shape) * dtype.itemsize
    + math.prod(m.recur_shape) * torch.float32.itemsize
  )
  block_bytes = (
    2 * num_full * block_size * math.prod(m.kv_shape) * dtype.itemsize
  )
  budget = (
    int(total * params.cache.gpu_memory_utilization)
    - (total - free) - gdn_bytes
  )
  return max(1, budget // block_bytes)

class BlockManager:
  def __init__(self, num_blocks: int, params: Params):
    self.params                     = params
    self.free_block_ids: deque[int] = deque(range(num_blocks))
    self.free_gdn_ids: deque[int]   = deque(
      range(self.params.scheduler.max_num_seqs),
    )

  def can_alloc(self, seq: Sequence) -> bool:
    return (
      bool(self.free_gdn_ids)
      and len(self.free_block_ids) >= seq.num_blocks
    )

  def alloc(self, seq: Sequence):
    seq.gdn_id = self.free_gdn_ids.popleft()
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

  def dealloc(self, seq: Sequence):
    self.free_block_ids.extend(seq.block_table)
    self.free_gdn_ids.append(seq.gdn_id)
    seq.block_table.clear()
    seq.gdn_id = -1
    seq.num_cached_tokens = 0

  def rollback(self, seq: Sequence, num_tokens: int):
    block_size = self.params.cache.block_size
    remain = max(0, seq.num_tokens - num_tokens)
    keep = (remain + block_size - 1) // block_size
    if keep < len(seq.block_table):
      self.free_block_ids.extend(seq.block_table[keep:])
      del seq.block_table[keep:]
