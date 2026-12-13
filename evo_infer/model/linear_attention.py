import torch
from torch import nn

from ..ops.gdn import (
  batch_causal_conv1d, can_use_fused_gdn_decode, fused_chunk_gdn,
  fused_gdn_decode,
)
from ..utils.norm import RMSNormGated

class LinearAttention(nn.Module):
  def __init__(self, layer_id, params):
    super().__init__()
    self.layer_id = layer_id
    self.params = params
    m = params.model

    self.in_proj_qkv = nn.Linear(m.hidden_size, m.conv_dim, bias=False)
    self.in_proj_a = nn.Linear(m.hidden_size, m.num_linear_v_heads, bias=False)
    self.in_proj_b = nn.Linear(m.hidden_size, m.num_linear_v_heads, bias=False)
    self.in_proj_z = nn.Linear(m.hidden_size, m.v_dim, bias=False)

    self.conv1d = nn.Conv1d(
      in_channels=m.conv_dim,
      out_channels=m.conv_dim,
      kernel_size=m.num_linear_kernel,
      groups=m.conv_dim,
      padding=m.num_linear_kernel - 1,
      bias=False,
    )

    self.dt_bias = nn.Parameter(torch.ones(m.num_linear_v_heads))
    self.A_log = nn.Parameter(torch.zeros(m.num_linear_v_heads))
    self.norm = RMSNormGated(m.linear_head_dim)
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

    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x)
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)
    if batch_ctx.gdn_trace is not None:
      batch_ctx.gdn_trace[self.layer_id] = (qkv, a, b)

    qkv = batch_causal_conv1d(
      qkv, self._conv_weight(), cache.conv_state[self.layer_id], batch_ctx,
    )

    fn = (
      fused_gdn_decode
      if can_use_fused_gdn_decode(qkv, m.linear_head_dim, batch_ctx)
      else fused_chunk_gdn
    )
    out = fn(
      qkv, z, a, b, self.A_log, self.dt_bias, self.norm.weight,
      cache.recur_state[self.layer_id], batch_ctx,
      m.num_linear_kq_heads, m.num_linear_v_heads, m.rms_norm_eps,
    )
    return self.out_proj(out)

  def replay_gdn(self, qkv, z, a, b, cache, batch_ctx):
    m = self.params.model
    qkv = batch_causal_conv1d(
      qkv, self._conv_weight(), cache.conv_state[self.layer_id], batch_ctx,
    )
    fn = (
      fused_gdn_decode
      if can_use_fused_gdn_decode(qkv, m.linear_head_dim, batch_ctx)
      else fused_chunk_gdn
    )
    fn(
      qkv, z, a, b, self.A_log, self.dt_bias, self.norm.weight,
      cache.recur_state[self.layer_id], batch_ctx,
      m.num_linear_kq_heads, m.num_linear_v_heads, m.rms_norm_eps,
    )
