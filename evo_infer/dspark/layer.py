import torch
import torch.nn.functional as F
from torch import nn

from ..ops.activation import silu_and_mul
from ..ops.attention.paged_attn import paged_cross_attention
from ..ops.norm import fused_add_rms_norm
from ..ops.rope import apply_interleaved_rope, split_qkv_interleaved_rope
from ..params import RMS_NORM_EPS
from ..utils.mlp import GatedMLP
from ..utils.norm import RMSNorm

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
    self._qkv_key  = None
    self._qkv_w    = None

  def _packed_qkv(self):
    q, k, v = self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
    key = (
      q.data_ptr(), k.data_ptr(), v.data_ptr(),
      -1 if q.is_inference() else q._version,
      -1 if k.is_inference() else k._version,
      -1 if v.is_inference() else v._version,
    )
    if self._qkv_key != key:
      self._qkv_w   = torch.cat((q, k, v), dim=0)
      self._qkv_key = key
    return self._qkv_w

  def project_kv(self, ctx, pos):
    m, d  = self.params.model, self.params.dspark
    h     = self.attn_norm(ctx)
    shape = (*ctx.shape[:-1], d.num_kv_heads, d.head_dim)
    k = apply_interleaved_rope(
      self.k_proj(h).view(shape), pos[..., None], m.base,
    )
    v = self.v_proj(h).view(shape)
    return k, v

  def forward(self, x, pos, k_cache, v_cache, paged_ctx, intra_mask):
    m, d    = self.params.model, self.params.dspark
    n, _    = x.shape
    nh, nkv = d.num_heads, d.num_kv_heads
    hd      = d.head_dim

    h   = self.attn_norm(x)
    qkv = F.linear(h, self._packed_qkv()).view(n, nh + 2 * nkv, hd)
    q, k_blk, v_blk = split_qkv_interleaved_rope(qkv, pos, nh, nkv, m.base)

    out  = paged_cross_attention(
      q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
    )
    z, x = fused_add_rms_norm(
      self.attn_out(out.reshape(n, nh * hd)), x,
      self.ffn.norm.weight, self.ffn.norm.eps,
    )
    return x + self.ffn.down(silu_and_mul(self.ffn.gate(z), self.ffn.up(z)))
