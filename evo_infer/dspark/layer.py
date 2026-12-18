import torch
import torch.nn.functional as F
from torch import nn

from ..ops.activation import silu_and_mul
from ..ops.norm import fused_add_rms_norm
from ..params import RMS_NORM_EPS
from ..utils.mlp import GatedMLP
from ..utils.norm import RMSNorm
from ..utils.rope import apply_interleaved_rope, split_qkv_interleaved_rope
from .attn import paged_cross_attention

class Layer(nn.Module):
  def __init__(self, params):
    super().__init__()
    m, d   = params.model, params.dspark
    assert d.num_heads % d.num_kv_heads == 0 and d.head_dim % 2 == 0
    dim    = m.hidden_size
    q_dim  = d.num_heads * d.head_dim
    kv_dim = d.num_kv_heads * d.head_dim

    self.params    = params
    self.attn_norm = RMSNorm(dim, RMS_NORM_EPS)
    self.q_proj    = nn.Linear(dim, q_dim, bias=False)
    self.k_proj    = nn.Linear(dim, kv_dim, bias=False)
    self.v_proj    = nn.Linear(dim, kv_dim, bias=False)
    self.attn_out  = nn.Linear(q_dim, dim, bias=False)
    self.ffn       = GatedMLP(dim, dim, dim)
    self._qkv_w    = None
    self._kv_w     = None
    self._gate_up_w = None

  def prepare(self):
    q_dim = self.q_proj.weight.size(0)
    self._qkv_w = torch.cat(
      (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0,
    )
    self._kv_w = self._qkv_w[q_dim:]
    self._gate_up_w = torch.cat(
      (self.ffn.gate.weight, self.ffn.up.weight), dim=0,
    )

  def project_kv(self, ctx, pos):
    m, d  = self.params.model, self.params.dspark
    h     = self.attn_norm(ctx)
    shape = (*ctx.shape[:-1], d.num_kv_heads, d.head_dim)
    if self._kv_w is not None:
      kv_d = d.num_kv_heads * d.head_dim
      k_raw, v_raw = F.linear(h, self._kv_w).split(kv_d, dim=-1)
    else:
      k_raw, v_raw = self.k_proj(h), self.v_proj(h)
    k = apply_interleaved_rope(k_raw.view(shape), pos, m.base)
    v = v_raw.view(shape)
    return k, v

  def forward(self, x, pos, k_cache, v_cache, paged_ctx, intra_mask):
    m, d    = self.params.model, self.params.dspark
    n, _    = x.shape
    nh, nkv = d.num_heads, d.num_kv_heads
    hd      = d.head_dim

    h   = self.attn_norm(x)
    qkv = F.linear(h, self._qkv_w).view(n, nh + 2 * nkv, hd)
    q, k_blk, v_blk = split_qkv_interleaved_rope(qkv, pos, nh, nkv, m.base)

    out  = paged_cross_attention(
      q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
    )
    z, x = fused_add_rms_norm(
      self.attn_out(out.reshape(n, nh * hd)), x,
      self.ffn.norm.weight, self.ffn.norm.eps,
    )
    if self._gate_up_w is not None:
      gate, up = F.linear(z, self._gate_up_w).chunk(2, dim=-1)
    else:
      gate, up = self.ffn.gate(z), self.ffn.up(z)
    return x + self.ffn.down(silu_and_mul(gate, up))
