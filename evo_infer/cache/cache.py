import torch

from ..model import constant

class Cache:
  def __init__(self, max_len, device="cuda", *, dtype=torch.bfloat16):
    self.seq_len, self.is_prefill = 0, True

    def alloc(full, shape, buf_dtype=dtype):
      ids = [
        i for i in range(constant.num_hidden_layers)
        if (i % constant.block == 3) == full
      ]
      buf = torch.zeros((len(ids), *shape), dtype=buf_dtype)
      out = [None] * constant.num_hidden_layers
      for j in range(len(ids)):
        out[ids[j]] = buf[j]
      return buf, out

    with torch.device(device):
      _, self.k_cache = alloc(True, (max_len, *constant.kv_shape))
      _, self.v_cache = alloc(True, (max_len, *constant.kv_shape))
      self.conv_buf, self.conv_state = alloc(False, constant.conv_shape)
      self.recur_buf, self.recur_state = alloc(
        False, constant.recur_shape, torch.float32,
      )

  def upd_kv_cache(self, i, k, v, *, temporary=False):
    beg = self.seq_len
    end = beg + k.shape[0]
    k_buf, v_buf = self.k_cache[i], self.v_cache[i]
    if temporary and end > k_buf.shape[0]:
      # 树的节点数可能超过可提交 token 的预算，溢出时只分配临时张量。
      return (
        torch.cat((k_buf[:beg], k.to(k_buf.dtype))),
        torch.cat((v_buf[:beg], v.to(v_buf.dtype))),
      )
    k_buf[beg : end] = k
    v_buf[beg : end] = v
    if temporary:
      return k_buf[:end], v_buf[:end]

  def upd_conv_cache(self, i, qkv):
    k_len = constant.linear_num_kernel - 1
    self.conv_state[i].copy_(
      torch.cat([self.conv_state[i], qkv], dim=1)[:, -k_len :],
    )

  def upd_recur_cache(self, i, state):
    self.recur_state[i].copy_(state)

  def snapshot(self):
    return (
      self.seq_len, self.is_prefill,
      self.conv_buf.clone(), self.recur_buf.clone(),
    )

  def restore(self, snapshot):
    self.seq_len, self.is_prefill, conv, recur = snapshot
    self.conv_buf.copy_(conv)
    self.recur_buf.copy_(recur)

  def reset(self):
    self.seq_len, self.is_prefill = 0, True
    self.conv_buf.zero_()
    self.recur_buf.zero_()
