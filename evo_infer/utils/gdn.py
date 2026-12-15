from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from ..ops.activation import silu_and_mul
from ..ops.gdn import (
  GDNContext, can_use_fused_gdn_decode, conv, fused_chunk_gdn,
  fused_gdn_decode,
)
from ..ops.norm import fused_add_rms_norm
from ..params import RMS_NORM_EPS
from .mlp import GatedMLP
from .norm import RMSNorm, RMSNormGated

CONV_KERNEL = 4
CONV_WIDTH  = CONV_KERNEL - 1

@lru_cache(maxsize=64)
def _single_gdn(length, device):
  return GDNContext.build([length], [0], device)

class GDN(nn.Module):
  def __init__(self, d, num_heads):
    super().__init__()

    self.num_heads = num_heads
    self.head_dim  = d // num_heads

    self.norm        = RMSNorm(d, RMS_NORM_EPS)
    self.in_proj_qkv = nn.Linear(d, 3 * d, bias=False)
    self.in_proj_a   = nn.Linear(d, num_heads, bias=False)
    self.in_proj_b   = nn.Linear(d, num_heads, bias=False)
    self.in_proj_z   = nn.Linear(d, d, bias=False)
    self.conv1d      = nn.Conv1d(
      3 * d, 3 * d, CONV_KERNEL, groups=3 * d, bias=False,
    )
    self.dt_bias    = nn.Parameter(torch.ones(num_heads))
    self.A_log      = nn.Parameter(torch.zeros(num_heads))
    self.norm_gated = RMSNormGated(self.head_dim, RMS_NORM_EPS)
    self.out_proj   = nn.Linear(d, d, bias=False)
    self.ffn        = GatedMLP(d, d * 2, d)
    self._in_w      = None
    self._conv_w    = None

  def prepare(self):
    ws = (
      self.in_proj_qkv.weight, self.in_proj_z.weight,
      self.in_proj_a.weight, self.in_proj_b.weight,
    )
    self._in_w   = torch.cat(ws, dim=0)
    self._conv_w = self.conv1d.weight.squeeze(1).t().contiguous()

  # x: (s, d) -> (s, d), conv_state, recur_state
  def forward_seq(self, x, conv_state, recur_state):
    s, d   = x.shape
    nh, hd = self.num_heads, self.head_dim
    h      = self.norm(x)
    proj   = F.linear(h, self._in_w)
    qkv, z, a, b = (
      t.contiguous() for t in proj.split((3 * d, d, nh, nh), dim=-1)
    )

    gdn = _single_gdn(s, z.device)
    if conv_state is None:
      conv_state = qkv.new_zeros((1, CONV_WIDTH, 3 * d))
    recur = (
      z.new_zeros((1, nh, hd, hd), dtype=torch.float32)
      if recur_state is None else recur_state.unsqueeze(0)
    )

    qkv = conv(qkv, self._conv_w, conv_state, gdn)
    fn  = (
      fused_gdn_decode if can_use_fused_gdn_decode(gdn) else fused_chunk_gdn
    )
    out = fn(
      qkv, z, a, b, self.A_log, self.dt_bias, self.norm_gated.weight,
      recur, gdn, nh, nh, self.norm_gated.eps,
    )

    z_ffn, x = fused_add_rms_norm(
      self.out_proj(out), x, self.ffn.norm.weight, self.ffn.norm.eps,
    )
    out = x + self.ffn.down(
      silu_and_mul(self.ffn.gate(z_ffn), self.ffn.up(z_ffn)),
    )
    return out, conv_state, recur[0]
