import torch
import torch.nn.functional as F
from torch import nn

from ..ops.attention.paged_attn import paged_cross_attention
from ..ops.rope import apply_interleaved_rope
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
    self.attn_norm = RMSNorm(dim)
    self.q_proj    = nn.Linear(dim, q_dim, bias=False)
    self.k_proj    = nn.Linear(dim, kv_dim, bias=False)
    self.v_proj    = nn.Linear(dim, kv_dim, bias=False)
    self.attn_out  = nn.Linear(q_dim, dim, bias=False)
    self.ffn       = GatedMLP(dim, dim, dim)

  def project_kv(self, ctx, pos):
    m, d  = self.params.model, self.params.dspark
    h     = self.attn_norm(ctx)
    shape = (*ctx.shape[:-1], d.num_kv_heads, d.head_dim)
    k = apply_interleaved_rope(
      self.k_proj(h).view(shape), pos[..., None], m.base,
    )
    v = self.v_proj(h).view(shape)
    return k, v

  def forward_paged(self, x, pos, k_cache, v_cache, paged_ctx, intra_mask):
    m, d    = self.params.model, self.params.dspark
    n, _    = x.shape
    nh, nkv = d.num_heads, d.num_kv_heads
    hd      = d.head_dim

    h     = self.attn_norm(x)
    q     = apply_interleaved_rope(
      self.q_proj(h).view(n, nh, hd), pos[:, None], m.base,
    )
    k_blk = apply_interleaved_rope(
      self.k_proj(h).view(n, nkv, hd), pos[:, None], m.base,
    )
    v_blk = self.v_proj(h).view(n, nkv, hd)

    out = paged_cross_attention(
      q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
    )
    x = x + self.attn_out(out.reshape(n, nh * hd))
    return x + self.ffn(x)

  def forward(self, x, pos, ctx_kv, attn_mask):
    m, d    = self.params.model, self.params.dspark
    b, s, _ = x.shape
    nh, nkv = d.num_heads, d.num_kv_heads
    hd      = d.head_dim

    h = self.attn_norm(x)
    q = apply_interleaved_rope(
      self.q_proj(h).view(b, s, nh, hd), pos[..., None], m.base,
    )
    k_blk = apply_interleaved_rope(
      self.k_proj(h).view(b, s, nkv, hd), pos[..., None], m.base,
    )
    v_blk = self.v_proj(h).view(b, s, nkv, hd)

    k_ctx, v_ctx = ctx_kv
    k   = torch.cat((k_ctx, k_blk), dim=1).transpose(1, 2)
    v   = torch.cat((v_ctx, v_blk), dim=1).transpose(1, 2)
    out = F.scaled_dot_product_attention(
      q.transpose(1, 2), k, v, attn_mask=attn_mask, enable_gqa=nh != nkv,
    )
    x = x + self.attn_out(out.transpose(1, 2).reshape(b, s, nh * hd))
    return x + self.ffn(x)
