from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from ..cache.cache import BatchContext
from ..ops.gdn import (
  batch_causal_conv1d, can_use_fused_gdn_decode, fused_chunk_gdn,
  fused_gdn_decode, gated_delta_recur,
)
from .mlp import GatedMLP
from .norm import RMS_NORM_EPS, RMSNorm, RMSNormGated

CONV_KERNEL = 4
CONV_WIDTH  = CONV_KERNEL - 1

# 给底层 GDN 融合算子造一个「单条序列、长度为 s」的轻量 BatchContext 包装器
@lru_cache(maxsize=64)
def _single_ctx(s, dev):
  q_off_t = torch.tensor([0, s], dtype=torch.int32, device=dev)
  gdn_t   = torch.zeros(1, dtype=torch.int32, device=dev)
  return BatchContext(
    True, [0, s], [s], [s], gdn_t, [[]], [0], q_off_t, gdn_t, s,
  )

class GDN(nn.Module):
  def __init__(self, d, num_heads):
    super().__init__()

    self.num_heads = num_heads
    self.head_dim  = d // num_heads

    self.norm        = RMSNorm(d)
    self.in_proj_qkv = nn.Linear(d, 3 * d, bias=False)
    self.in_proj_a   = nn.Linear(d, num_heads, bias=False)
    self.in_proj_b   = nn.Linear(d, num_heads, bias=False)
    self.in_proj_z   = nn.Linear(d, d, bias=False)
    self.conv1d      = nn.Conv1d(
      3 * d, 3 * d, CONV_KERNEL, groups=3 * d, bias=False,
    )
    self.dt_bias    = nn.Parameter(torch.ones(num_heads))
    self.A_log      = nn.Parameter(torch.zeros(num_heads))
    self.norm_gated = RMSNormGated(self.head_dim)
    self.out_proj   = nn.Linear(d, d, bias=False)
    self.ffn        = GatedMLP(d, d * 2, d)

  def _use_fused(self, x):
    return (
      not torch.is_grad_enabled() and x.is_cuda and self.head_dim == 128
      and all(t.dtype == torch.bfloat16 for t in (
        x, self.A_log, self.dt_bias, self.norm_gated.weight, self.conv1d.weight,
      ))
    )

  def _fused_gdn(self, qkv, z, a, b, conv_state, recur_state):
    s, d  = z.shape
    h, hd = self.num_heads, self.head_dim
    ctx   = _single_ctx(s, z.device)

    conv = (
      qkv.new_zeros((1, CONV_WIDTH, 3 * d))
      if conv_state is None else conv_state.clone()
    )
    recur = (
      z.new_zeros((1, h, hd, hd), dtype=torch.float32)
      if recur_state is None else recur_state.unsqueeze(0).clone()
    )

    conv_w = self.conv1d.weight.squeeze(1).t().contiguous()
    qkv    = batch_causal_conv1d(qkv, conv_w, conv, ctx)
    fn = (
      fused_gdn_decode
      if can_use_fused_gdn_decode(qkv, hd, ctx) else fused_chunk_gdn
    )
    out = fn(
      qkv, z, a, b, self.A_log, self.dt_bias, self.norm_gated.weight,
      recur, ctx, h, h, RMS_NORM_EPS,
    )
    return out, conv, recur[0]

  def _torch_gdn(self, qkv, z, a, b, conv_state, recur_state):
    s, d  = z.shape
    h, hd = self.num_heads, self.head_dim

    qkv_t = qkv.transpose(0, 1)
    if conv_state is None:
      conv_state = qkv_t.new_zeros((3 * d, CONV_WIDTH))
    window   = torch.cat((conv_state, qkv_t), dim=1)
    qkv      = F.silu(F.conv1d(window, self.conv1d.weight, groups=3 * d))
    new_conv = window[:, -CONV_WIDTH :]

    q, k, v = qkv.transpose(0, 1).reshape(s, 3, h, hd).unbind(1)
    q    = F.normalize(q.float(), p=2, dim=-1, eps=RMS_NORM_EPS) * (hd ** -0.5)
    k    = F.normalize(k.float(), p=2, dim=-1, eps=RMS_NORM_EPS)
    beta = b.sigmoid().float()
    g    = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    if recur_state is None:
      recur_state = z.new_zeros((h, hd, hd), dtype=torch.float32)
    out, new_recur = gated_delta_recur(q, k, v.float(), g, beta, recur_state)
    out = self.norm_gated(out.to(z.dtype).reshape(-1, hd), z.reshape(-1, hd))
    return out.reshape(s, d), new_conv, new_recur

  # x: (s, d) -> (s, d), conv_state, recur_state
  def forward_seq(self, x, conv_state, recur_state):
    h   = self.norm(x)
    qkv = self.in_proj_qkv(h)
    z   = self.in_proj_z(h)
    a   = self.in_proj_a(h)
    b   = self.in_proj_b(h)

    fn = self._fused_gdn if self._use_fused(x) else self._torch_gdn
    out, conv_state, recur_state = fn(qkv, z, a, b, conv_state, recur_state)

    x = x + self.out_proj(out)
    return x + self.ffn(x), conv_state, recur_state
