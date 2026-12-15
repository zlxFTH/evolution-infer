import math
from collections import deque

import torch

def gdn_state_bytes(params):
  m = params.model
  return m.num_gdn_layers * params.scheduler.max_seqs * (
    math.prod(m.conv_shape) * params.runtime.dtype.itemsize
    + math.prod(m.recur_shape) * torch.float32.itemsize
  )

def auto_num_blocks(params, block_bytes, reserve_bytes):
  device     = params.runtime.device
  dtype      = params.runtime.dtype
  block_size = params.cache.block_size
  m          = params.model

  assert device.type == "cuda"

  kv_bytes = (
    2 * m.num_full_layers * block_size * math.prod(m.kv_shape) * dtype.itemsize
  )
  if kv_bytes + block_bytes == 0:
    # Without paged KV tensors, only the scheduler needs block IDs.
    tokens = params.runtime.max_tot_tokens
    pages  = (tokens + block_size - 1) // block_size
    return params.scheduler.max_seqs * pages

  free, total = torch.cuda.mem_get_info(device)
  limit       = int(total * params.cache.gpu_memory_utilization)
  used        = total - free
  budget      = limit - used - gdn_state_bytes(params) - reserve_bytes
  return max(1, budget // (kv_bytes + block_bytes))

class BlockManager:
  def __init__(self, num_blocks, params):
    self.params         = params
    self.free_block_ids = deque(range(num_blocks))
    self.free_gdn_ids   = deque(
      range(self.params.scheduler.max_seqs),
    )

  def can_alloc(self, seq):
    return (
      bool(self.free_gdn_ids)
      and len(self.free_block_ids) >= seq.num_blocks
    )

  def alloc(self, seq):
    seq.gdn_id = self.free_gdn_ids.popleft()
    self.may_append(seq, 0)

  def _blocks_to_append(self, seq, num_tokens):
    block_size = self.params.cache.block_size
    end = seq.num_tokens + num_tokens
    return (end + block_size - 1) // block_size - len(seq.block_table)

  def can_append(self, seq, num_tokens):
    return len(self.free_block_ids) >= self._blocks_to_append(seq, num_tokens)

  def may_append(self, seq, num_tokens):
    for _ in range(self._blocks_to_append(seq, num_tokens)):
      seq.block_table.append(self.free_block_ids.popleft())

  def dealloc(self, seq):
    self.free_block_ids.extend(seq.block_table)
    self.free_gdn_ids.append(seq.gdn_id)
    seq.block_table.clear()
    seq.gdn_id = -1
    seq.num_cached_tokens = 0

  def rollback(self, seq, num_tokens):
    block_size = self.params.cache.block_size
    remain = max(0, seq.num_tokens - num_tokens)
    keep = (remain + block_size - 1) // block_size
    if keep < len(seq.block_table):
      self.free_block_ids.extend(seq.block_table[keep:])
      del seq.block_table[keep:]
