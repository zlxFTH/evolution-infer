import torch
from torch import nn

from ..ops.gdn import (
  can_use_fused_gdn_decode, conv, fused_chunk_gdn, fused_gdn_decode,
)
from ..utils.norm import RMSNormGated

class LinearAttention(nn.Module):
  def __init__(self, layer_id, params):
    super().__init__()
    self.layer_id = layer_id
    self.params = params
    m = params.model

    self.in_proj = nn.Linear(
      m.hidden_size, m.conv_dim + m.v_dim + 2 * m.num_linear_v_heads,
      bias=False,
    )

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
    self.norm = RMSNormGated(m.linear_head_dim, m.rms_norm_eps)
    self.out_proj = nn.Linear(m.v_dim, m.hidden_size, bias=False)
    self._conv_w = None

  def prepare(self):
    self._conv_w = self.conv1d.weight.squeeze(1).t().contiguous()

  def _apply_gdn(self, qkv, z, a, b, cache, gdn, write_out=True):
    m    = self.params.model
    qkv  = conv(qkv, self._conv_w, cache.conv_state[self.layer_id], gdn)
    args = (
      self.A_log, self.dt_bias, self.norm.weight,
      cache.recur_state[self.layer_id],
    )
    tail = (m.num_linear_kq_heads, m.num_linear_v_heads, self.norm.eps)
    if gdn.parts is None:
      fn = (
        fused_gdn_decode if can_use_fused_gdn_decode(gdn) else fused_chunk_gdn
      )
      return fn(qkv, z, a, b, *args, gdn, *tail, write_out=write_out)

    small, large, ix = gdn.parts
    out = fused_gdn_decode(
      qkv, z, a, b, *args, small, *tail, write_out=write_out,
    )
    y = fused_chunk_gdn(
      qkv[ix], z[ix] if write_out else None, a[ix], b[ix],
      *args, large, *tail, write_out=write_out,
    )
    if not write_out:
      return y
    out[ix] = y
    return out

  def forward(self, x, cache, ctx):
    m = self.params.model
    qkv, z, a, b = self.in_proj(x).split(
      (m.conv_dim, m.v_dim, m.num_linear_v_heads, m.num_linear_v_heads),
      dim=-1,
    )
    if ctx.gdn_trace is not None:
      ctx.gdn_trace[self.layer_id] = (qkv, a, b)
    return self.out_proj(self._apply_gdn(qkv, z, a, b, cache, ctx.gdn))

  def replay_gdn(self, qkv, a, b, cache, gdn):
    self._apply_gdn(qkv, None, a, b, cache, gdn, write_out=False)
