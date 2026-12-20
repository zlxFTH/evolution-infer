import torch

from .block_manager import gdn_slots_per_seq

class PagedCache:
  def __init__(self, num_blocks, params):
    self.num_blocks = num_blocks
    self.params     = params
    device      = params.runtime.device
    dtype       = params.runtime.dtype
    m           = params.model

    def alloc(full, shape, dtype):
      ids = [i for i in range(m.num_layers) if m.is_full(i) == full]
      buf = torch.empty((len(ids), *shape), dtype=dtype, device=device)
      layers = [None] * m.num_layers
      for j, i in enumerate(ids):
        layers[i] = buf[j]
      return buf, layers

    paged_shape = (
      num_blocks, self.params.cache.block_size, *m.kv_shape,
    )
    self.k_buf, self.k_cache = alloc(True, paged_shape, dtype)
    self.v_buf, self.v_cache = alloc(True, paged_shape, dtype)
    gdn_slots = params.scheduler.max_seqs * gdn_slots_per_seq(params)
    self.conv_buf, self.conv_state = alloc(
      False, (gdn_slots, *m.conv_shape),
      dtype,
    )
    self.recur_buf, self.recur_state = alloc(
      False, (gdn_slots, *m.recur_shape),
      torch.float32,
    )
    self.conv_buf.zero_()
    self.recur_buf.zero_()

  def copy_prefix(self, src, dst, count):
    for buf in (self.k_buf, self.v_buf):
      buf[:, dst, :count].copy_(buf[:, src, :count])

  def reset_gdn(self, gdn_id):
    self.conv_buf[:, gdn_id].zero_()
    self.recur_buf[:, gdn_id].zero_()
