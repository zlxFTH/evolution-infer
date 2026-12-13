from dataclasses import dataclass

import torch

@dataclass(slots=True)
class BatchContext:
  is_prefill  : bool
  q_offsets   : list[int]
  q_lens      : list[int]
  kv_lens     : list[int]
  kv_slots    : torch.Tensor
  block_tables: list[list[int]]
  gdn_ids     : list[int]
  q_offsets_t : torch.Tensor
  gdn_ids_t   : torch.Tensor
  max_q_len    : int
  attn_plan    : object = None
  gdn_chunks   : object = None
  need_selected: bool   = True
  gdn_trace    : object = None

def single_ctx(length, block_size, device):
  pages = (length + block_size - 1) // block_size
  return BatchContext(
    True, [0, length], [length], [length],
    torch.arange(length, dtype=torch.long, device=device),
    [list(range(pages))], [0],
    torch.tensor([0, length], dtype=torch.int32, device=device),
    torch.zeros(1, dtype=torch.int32, device=device),
    length,
  )

class PagedCache:
  def __init__(self, num_blocks, params):
    self.num_blocks = num_blocks
    self.params     = params
    device      = params.runtime.device
    dtype       = params.runtime.dtype
    m           = params.model

    def alloc(full, shape, dtype):
      ids = [
        i
        for i in range(m.num_layers)
          if (i % m.block == 3) == full
      ]
      buf = torch.empty((len(ids), *shape), dtype=dtype, device=device)
      layers = [None] * m.num_layers
      for j, i in enumerate(ids):
        layers[i] = buf[j]
      return buf, layers

    paged_shape = (
      num_blocks, self.params.cache.block_size, *m.kv_shape,
    )
    _, self.k_cache = alloc(True, paged_shape, dtype)
    _, self.v_cache = alloc(True, paged_shape, dtype)
    self.conv_buf, self.conv_state = alloc(
      False, (self.params.scheduler.max_seqs, *m.conv_shape),
      dtype,
    )
    self.recur_buf, self.recur_state = alloc(
      False, (self.params.scheduler.max_seqs, *m.recur_shape),
      torch.float32,
    )

  def reset_gdn(self, gdn_id):
    self.conv_buf[:, gdn_id].zero_()
    self.recur_buf[:, gdn_id].zero_()

  def snapshot_gdn(self, gdn_ids):
    return self.conv_buf[:, gdn_ids], self.recur_buf[:, gdn_ids]

  def restore_gdn(self, gdn_ids, snap):
    self.conv_buf[:, gdn_ids], self.recur_buf[:, gdn_ids] = snap
