import torch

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
    self.conv_buf.zero_()
    self.recur_buf.zero_()

  def reset_gdn(self, gdn_id):
    self.conv_buf[:, gdn_id].zero_()
    self.recur_buf[:, gdn_id].zero_()

  def snapshot_gdn(self, gdn_ids):
    return self.conv_buf[:, gdn_ids], self.recur_buf[:, gdn_ids]

  def restore_gdn(self, gdn_ids, snap):
    self.conv_buf[:, gdn_ids], self.recur_buf[:, gdn_ids] = snap
