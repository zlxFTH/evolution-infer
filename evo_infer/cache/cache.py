from dataclasses import dataclass

import torch

@dataclass(slots=True)
class BatchContext:
  is_prefill  : bool
  cu_seqlens_q: list[int]
  seqlens_q   : list[int]
  context_lens: list[int]
  slot_mapping: torch.Tensor
  block_tables: list[list[int]]
  gdn_ids     : list[int]

class PagedCache:
  def __init__(self, num_blocks, params):
    self.params = params
    device      = params.runtime.device
    dtype       = params.runtime.dtype
    m           = params.model

    def alloc(full, shape, dtype):
      ids = [
        i
        for i in range(m.num_hidden_layers)
          if (i % m.block == 3) == full
      ]
      buf = torch.empty((len(ids), *shape), dtype=dtype, device=device)
      layers = [None] * m.num_hidden_layers
      for j, i in enumerate(ids):
        layers[i] = buf[j]
      return buf, layers

    paged_shape = (
      num_blocks, self.params.cache.block_size, *m.kv_shape,
    )
    _, self.k_cache = alloc(True, paged_shape, dtype)
    _, self.v_cache = alloc(True, paged_shape, dtype)
    self.conv_buf, self.conv_state = alloc(
      False, (self.params.scheduler.max_num_seqs, *m.conv_shape),
      dtype,
    )
    self.recur_buf, self.recur_state = alloc(
      False, (self.params.scheduler.max_num_seqs, *m.recur_shape),
      torch.float32,
    )

  def reset_gdn(self, gdn_id):
    self.conv_buf[:, gdn_id].zero_()
    self.recur_buf[:, gdn_id].zero_()

  def gather_kv(self, layer_id, block_table, ctx_len):
    k, v = self.k_cache[layer_id], self.v_cache[layer_id]
    block_size = self.params.cache.block_size
    pages = (ctx_len + block_size - 1) // block_size
    ids = torch.tensor(block_table[:pages], dtype=torch.long, device=k.device)
    return (
      k.index_select(0, ids).flatten(0, 1)[:ctx_len],
      v.index_select(0, ids).flatten(0, 1)[:ctx_len],
    )

  def snapshot_gdn(self, gdn_ids):
    return self.conv_buf[:, gdn_ids], self.recur_buf[:, gdn_ids]

  def restore_gdn(self, gdn_ids, snap):
    self.conv_buf[:, gdn_ids], self.recur_buf[:, gdn_ids] = snap
