from dataclasses import dataclass

import torch

from ..model import constant

@dataclass(slots=True)
class BatchContext:
  is_prefill: bool
  cu_seqlens_q: list[int]
  seqlens_q: list[int]
  context_lens: list[int]
  slot_mapping: torch.Tensor
  block_tables: list[list[int]]
  gdn_slots: list[int]

class PagedCache:
  """Paged KV and per-sequence GDN state. Reset a slot before its first use."""

  def __init__(
    self, num_blocks, block_size, max_num_seqs, device="cuda",
    *, dtype=torch.bfloat16,
  ):
    self.block_size = block_size

    def alloc(full, shape, dtype):
      ids = [
        i for i in range(constant.num_hidden_layers)
        if (i % constant.block == 3) == full
      ]
      buf = torch.empty((len(ids), *shape), dtype=dtype, device=device)
      layers = [None] * constant.num_hidden_layers
      for j, i in enumerate(ids):
        layers[i] = buf[j]
      return buf, layers

    paged_shape = (num_blocks, block_size, *constant.kv_shape)
    _, self.k_cache = alloc(True, paged_shape, dtype)
    _, self.v_cache = alloc(True, paged_shape, dtype)
    self.conv_buf, self.conv_state = alloc(
      False, (max_num_seqs, *constant.conv_shape), dtype,
    )
    self.recur_buf, self.recur_state = alloc(
      False, (max_num_seqs, *constant.recur_shape), torch.float32,
    )

  def reset_gdn_slot(self, slot):
    self.conv_buf[:, slot].zero_()
    self.recur_buf[:, slot].zero_()

  def gather_kv(self, layer_id, block_table, ctx_len):
    k, v = self.k_cache[layer_id], self.v_cache[layer_id]
    pages = (ctx_len + self.block_size - 1) // self.block_size
    ids = torch.tensor(block_table[:pages], dtype=torch.long, device=k.device)
    return (
      k.index_select(0, ids).flatten(0, 1)[:ctx_len],
      v.index_select(0, ids).flatten(0, 1)[:ctx_len],
    )

  def snapshot_gdn(self, slots):
    return self.conv_buf[:, slots], self.recur_buf[:, slots]

  def restore_gdn(self, slots, snap):
    self.conv_buf[:, slots], self.recur_buf[:, slots] = snap
