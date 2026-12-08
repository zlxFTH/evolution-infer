import torch
from torch import nn
import torch.nn.functional as F

from ..ops.gdn import (
  batch_causal_conv1d, batch_gated_delta, can_use_chunk_gdn_tl,
  can_use_fused_gdn_decode, fused_chunk_gdn_prefill, fused_gdn_decode,
)
from .norm import RMSNormGated

class LinearAttention(nn.Module):
  def __init__(self, layer_id, params):
    super().__init__()
    self.layer_id = layer_id
    self.params = params
    m = params.model

    self.in_proj_qkv = nn.Linear(m.hidden_size, m.conv_dim, bias=False)
    self.in_proj_a = nn.Linear(m.hidden_size, m.linear_num_v_heads, bias=False)
    self.in_proj_b = nn.Linear(m.hidden_size, m.linear_num_v_heads, bias=False)
    self.in_proj_z = nn.Linear(m.hidden_size, m.v_dim, bias=False)

    self.conv1d = nn.Conv1d(
      in_channels=m.conv_dim,
      out_channels=m.conv_dim,
      kernel_size=m.linear_num_kernel,
      groups=m.conv_dim,
      padding=m.linear_num_kernel - 1,
      bias=False,
    )

    self.dt_bias = nn.Parameter(torch.ones(m.linear_num_v_heads))
    self.A_log = nn.Parameter(torch.zeros(m.linear_num_v_heads))
    self.norm = RMSNormGated(m.linear_head_dim, m.rms_norm_eps)
    self.out_proj = nn.Linear(m.v_dim, m.hidden_size, bias=False)
    self._conv_w = None

  def _conv_weight(self):
    w = self.conv1d.weight
    if (
      self._conv_w is None or self._conv_w.dtype != w.dtype
      or self._conv_w.device != w.device
    ):
      self._conv_w = w.squeeze(1).t().contiguous()
    return self._conv_w

  def forward(self, x, cache, batch_ctx):
    m = self.params.model
    seq_len = x.shape[0]

    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x)
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)

    qkv = batch_causal_conv1d(
      qkv, self._conv_weight(), cache.conv_state[self.layer_id], batch_ctx,
    )

    if can_use_fused_gdn_decode(qkv, m.linear_head_dim, batch_ctx):
      out = fused_gdn_decode(
        qkv, z, a, b, self.A_log, self.dt_bias, self.norm.weight,
        cache.recur_state[self.layer_id], batch_ctx,
        m.linear_num_kq_heads, m.linear_num_v_heads, m.rms_norm_eps,
      )
      return self.out_proj(out)

    if can_use_chunk_gdn_tl(qkv, m.linear_head_dim):
      out = fused_chunk_gdn_prefill(
        qkv, z, a, b, self.A_log, self.dt_bias, self.norm.weight,
        cache.recur_state[self.layer_id], batch_ctx,
        m.linear_num_kq_heads, m.linear_num_v_heads, m.rms_norm_eps,
      )
      return self.out_proj(out)

    z = z.view(seq_len, m.linear_num_v_heads, m.linear_head_dim)

    q, k, v = torch.split(qkv, [m.qk_dim, m.qk_dim, m.v_dim], dim=-1)
    q = q.reshape(seq_len, m.linear_num_kq_heads, -1)
    k = k.reshape(seq_len, m.linear_num_kq_heads, -1)
    v = v.reshape(seq_len, m.linear_num_v_heads, -1)

    # 原地复制，不是拼接
    repeat = m.linear_num_v_heads // m.linear_num_kq_heads
    q = q.repeat_interleave(repeat, dim=1)
    k = k.repeat_interleave(repeat, dim=1)

    # 下面全部用 float32
    q = (
      F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
      * (m.linear_head_dim ** -0.5)
    )
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    # Match Qwen3_5GatedDeltaNet: apply sigmoid before casting to FP32.
    beta = b.sigmoid().float()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    out = batch_gated_delta(
      q, k, v, g, beta, cache.recur_state[self.layer_id], batch_ctx,
    )

    out = out.to(x.dtype)
    out = self.norm(
      out.reshape(-1, m.linear_head_dim), z.reshape(-1, m.linear_head_dim),
    )
    return self.out_proj(out.reshape(seq_len, -1))
