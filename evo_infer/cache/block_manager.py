import math
from collections import deque

import torch

_DSPARK_MODES = ("dspark", "copygen+dspark", "copy_locator+dspark", "mix")

def _spec_reserve_bytes(params, gdn_bytes):
  mode = params.spec.mode
  if mode == "none":
    return 0
  # Snapshot buffer for GDN rollback plus non-paged locator session caches.
  elems = (
    3 * params.spec.locator_dim
    if mode in ("copy_locator", "copy_locator+dspark", "mix") else 0
  )
  cap = params.scheduler.max_seqs * params.runtime.max_tot_tokens
  return gdn_bytes + cap * elems * params.runtime.dtype.itemsize

def auto_num_blocks(params):
  device     = params.runtime.device
  dtype      = params.runtime.dtype
  block_size = params.cache.block_size
  m          = params.model

  assert device.type == "cuda"

  free, total = torch.cuda.mem_get_info(device)
  num_full = m.num_layers // m.block
  num_gdn  = m.num_layers - num_full

  gdn_bytes = num_gdn * params.scheduler.max_seqs * (
    math.prod(m.conv_shape) * dtype.itemsize
    + math.prod(m.recur_shape) * torch.float32.itemsize
  )
  block_bytes = (
    2 * num_full * block_size * math.prod(m.kv_shape) * dtype.itemsize
  )
  if params.spec.mode in _DSPARK_MODES:
    d = params.dspark
    block_bytes += (
      2 * d.num_layers * block_size * d.num_kv_heads * d.head_dim
      * dtype.itemsize
    )
  reserve = gdn_bytes + _spec_reserve_bytes(params, gdn_bytes)
  budget  = (
    int(total * params.cache.gpu_memory_utilization)
    - (total - free) - reserve
  )
  return max(1, budget // block_bytes)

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
