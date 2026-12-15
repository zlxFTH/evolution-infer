from torch import nn

from ..ops.activation import mul_sigmoid
from ..ops.attention import paged_attention
from ..ops.rope import fused_qk_norm_rope
from ..utils.norm import RMSNorm

class Attention(nn.Module):
  def __init__(self, layer_id, params, rope):
    super().__init__()
    self.layer_id = layer_id
    self.params = params
    m      = params.model
    q_dim  = m.num_heads * m.head_dim * 2
    kv_dim = m.num_kv_heads * m.head_dim

    self.qkv_proj = nn.Linear(m.hidden_size, q_dim + 2 * kv_dim, bias=False)
    self.o_proj   = nn.Linear(
      m.num_heads * m.head_dim, m.hidden_size, bias=False,
    )

    self.q_norm = RMSNorm(m.head_dim, m.rms_norm_eps)
    self.k_norm = RMSNorm(m.head_dim, m.rms_norm_eps)
    self.rope   = rope

  def forward(self, x, cache, ctx):
    m         = self.params.model
    k_cache   = cache.k_cache[self.layer_id]
    v_cache   = cache.v_cache[self.layer_id]
    is_ragged = ctx.attn_plan[0] == "ragged"
    q, k, v, gate = fused_qk_norm_rope(
      self.qkv_proj(x), ctx.positions, ctx.kv_slots,
      self.rope.cos_cached, self.rope.sin_cached,
      self.q_norm.weight, self.k_norm.weight, k_cache, v_cache,
      m.num_heads, m.num_kv_heads, self.q_norm.eps, is_ragged,
    )
    out = paged_attention(q, k, v, k_cache, v_cache, ctx)
    return self.o_proj(mul_sigmoid(out.reshape(x.shape[0], -1), gate))
