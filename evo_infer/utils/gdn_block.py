from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from ..cache.cache import BatchContext
from ..model.mlp import GatedMLP
from ..model.norm import RMS_NORM_EPS, RMSNorm, RMSNormGated
from ..ops.gdn import (
  batch_causal_conv1d, can_use_fused_gdn_decode, fused_chunk_gdn,
  fused_gdn_decode, gated_delta_recur,
)

@lru_cache(maxsize=64)
def _gdn_single_ctx(s, dev):
  q_off_t = torch.tensor([0, s], dtype=torch.int32, device=dev)
  gdn_t = torch.zeros(1, dtype=torch.int32, device=dev)
  return BatchContext(
    True, [0, s], [s], [s], gdn_t, [[]], [0], q_off_t, gdn_t, s,
  )

class GDNBlock(nn.Module):
  N_HEADS = 4
  CONV_KERNEL = 4

  def __init__(self, d, n_heads):
    super().__init__()
    self.d = d
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.norm = RMSNorm(d, RMS_NORM_EPS)
    self.in_proj_qkv = nn.Linear(d, 3 * d, bias=False)
    self.in_proj_a = nn.Linear(d, n_heads, bias=False)
    self.in_proj_b = nn.Linear(d, n_heads, bias=False)
    self.in_proj_z = nn.Linear(d, d, bias=False)
    self.conv1d = nn.Conv1d(
      in_channels=3 * d, out_channels=3 * d,
      kernel_size=self.CONV_KERNEL, groups=3 * d,
      padding=self.CONV_KERNEL - 1, bias=False,
    )
    self.dt_bias = nn.Parameter(torch.ones(n_heads))
    self.A_log = nn.Parameter(torch.zeros(n_heads))
    self.norm_gated = RMSNormGated(self.head_dim, RMS_NORM_EPS)
    self.out_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)
    self._conv_w = None

  def _conv_weight(self):
    w = self.conv1d.weight
    if (
      self._conv_w is None or self._conv_w.dtype != w.dtype
      or self._conv_w.device != w.device
    ):
      self._conv_w = w.squeeze(1).t().contiguous()
    return self._conv_w

  def _can_fast_path(self, states):
    return (
      not torch.is_grad_enabled() and states.is_cuda
      and states.dtype == torch.bfloat16 and self.head_dim == 128
      and self.A_log.dtype == torch.bfloat16
      and self.dt_bias.dtype == torch.bfloat16
      and self.norm_gated.weight.dtype == torch.bfloat16
      and self.conv1d.weight.dtype == torch.bfloat16
    )

  def forward_seq(self, states, conv_state, recur_state):
    s, d = states.shape
    h, hd = self.n_heads, self.head_dim
    x = self.norm(states)
    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x)
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)
    width = self.CONV_KERNEL - 1
    if self._can_fast_path(states):
      ctx = _gdn_single_ctx(s, states.device)
      if conv_state is None:
        conv_state = qkv.new_zeros((1, width, 3 * d))
      else:
        conv_state = conv_state.clone()
      if recur_state is None:
        recur_buf = states.new_zeros((1, h, hd, hd), dtype=torch.float32)
      else:
        recur_buf = recur_state.unsqueeze(0).clone()
      qkv = batch_causal_conv1d(qkv, self._conv_weight(), conv_state, ctx)
      fn = (
        fused_gdn_decode
        if can_use_fused_gdn_decode(qkv, hd, ctx)
        else fused_chunk_gdn
      )
      out = fn(
        qkv, z, a, b, self.A_log, self.dt_bias, self.norm_gated.weight,
        recur_buf, ctx, h, h, RMS_NORM_EPS,
      )
      states = states + self.out_proj(out)
      return states + self.ffn(states), conv_state, recur_buf[0]

    z = z.view(s, h, hd)
    qkv_t = qkv.transpose(0, 1)
    if conv_state is None:
      conv_state = qkv_t.new_zeros((qkv_t.size(0), width))
    window = torch.cat((conv_state, qkv_t), dim=1)
    qkv = F.silu(F.conv1d(window, self.conv1d.weight, groups=window.size(0)))
    new_conv = window[:, window.size(1) - width:]
    q, k, v = torch.split(qkv.transpose(0, 1), [d, d, d], dim=-1)
    q = q.reshape(s, h, hd)
    k = k.reshape(s, h, hd)
    v = v.reshape(s, h, hd)
    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (hd ** -0.5)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    beta = b.sigmoid().float()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if recur_state is None:
      recur_state = states.new_zeros((h, hd, hd), dtype=torch.float32)
    out, new_recur = gated_delta_recur(q, k, v, g, beta, recur_state)
    out = out.to(states.dtype)
    out = self.norm_gated(out.reshape(-1, hd), z.reshape(-1, hd))
    states = states + self.out_proj(out.reshape(s, -1))
    return states + self.ffn(states), new_conv, new_recur
