import math
from collections import deque

import torch

def gdn_slots_per_seq(params):
  return 2 if params.spec.mode != "none" else 1

def calc_gdn_bytes(params):
  m = params.model
  slots = params.scheduler.max_seqs * gdn_slots_per_seq(params)
  return m.num_gdn_layers * slots * (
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

  free, total = torch.cuda.mem_get_info(device)
  limit       = int(total * params.cache.gpu_memory_utilization)
  used        = total - free
  budget      = limit - used - calc_gdn_bytes(params) - reserve_bytes
  return max(1, budget // (kv_bytes + block_bytes))

class BlockManager:
  def __init__(self, num_blocks, params, cache):
    self.params         = params
    self.cache          = cache
    self.free_block_ids = deque(range(num_blocks))
    self.free_gdn_ids   = deque(
      range(self.params.scheduler.max_seqs),
    )

  def calc_num_blocks(self, num_tokens):
    block_size = self.params.cache.block_size
    return (num_tokens + block_size - 1) // block_size

  def alloc(self, seq):
    seq.gdn = self.free_gdn_ids.popleft()
    self.sync(seq)

  def sync(self, seq):
    self.resize(seq.block_table, seq.num_tokens)

  def resize(self, table, num_tokens):
    need = self.calc_num_blocks(num_tokens)
    have = len(table)
    if need > have:
      for _ in range(need - have):
        table.append(self.free_block_ids.popleft())
    elif need < have:
      self.free_block_ids.extend(table[need:])
      del table[need:]

  def borrow_shadow(self, seq, draft_len):
    cached = seq.num_cached_tokens
    page, offset = divmod(cached, self.params.cache.block_size)
    table = seq.block_table[:page]
    self.resize(table, cached + 1 + draft_len)
    if offset:
      self.cache.copy_prefix(seq.block_table[page], table[page], offset)
    # Only the upper slot is scratch. The free base must stay clean.
    slot = self.params.scheduler.max_seqs + self.free_gdn_ids.pop()
    return table, slot

  def release_shadow(self, seq, table, slot, promote):
    page, offset = divmod(seq.num_cached_tokens, self.params.cache.block_size)
    self.free_gdn_ids.append(slot - self.params.scheduler.max_seqs)
    if promote:
      seq.block_table, table = table, seq.block_table
    self.free_block_ids.extend(table[page:])
    if promote and offset:
      return table[page], seq.block_table[page], offset

  def dealloc(self, seq):
    max_seqs = self.params.scheduler.max_seqs
    base = seq.gdn % max_seqs
    self.cache.reset_gdn(base)
    self.free_block_ids.extend(seq.block_table)
    self.free_gdn_ids.append(base)
    seq.block_table.clear()
    seq.gdn = None
    seq.num_cached_tokens = 0
