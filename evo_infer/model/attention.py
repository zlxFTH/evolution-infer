import torch
from torch import nn

from ..ops.activation import mul_sigmoid
from ..ops.attention import paged_attention
from ..ops.rope import can_use_fused_qk_norm_rope, fused_qk_norm_rope
from ..utils.norm import RMSNorm

class Attention(nn.Module):
  def __init__(self, layer_id, params, rope):
    super().__init__()
    self.layer_id = layer_id
    self.params = params
    m = params.model

    self.q_proj = nn.Linear(
      m.hidden_size, m.num_heads * m.head_dim * 2, bias=False,
    )
    self.k_proj = nn.Linear(
      m.hidden_size, m.num_kv_heads * m.head_dim, bias=False,
    )
    self.v_proj = nn.Linear(
      m.hidden_size, m.num_kv_heads * m.head_dim, bias=False,
    )
    self.o_proj = nn.Linear(
      m.num_heads * m.head_dim, m.hidden_size, bias=False,
    )

    self.q_norm = RMSNorm(m.head_dim, m.rms_norm_eps)
    self.k_norm = RMSNorm(m.head_dim, m.rms_norm_eps)
    self.rope   = rope

  def forward(self, x, cache, batch):
    m         = self.params.model
    seq_len   = x.shape[0]
    positions = batch.positions

    q_gate = self.q_proj(x).view(seq_len, m.num_heads, m.head_dim * 2)
    k = self.k_proj(x).view(seq_len, m.num_kv_heads, m.head_dim)
    v = self.v_proj(x).view(seq_len, m.num_kv_heads, m.head_dim)

    if can_use_fused_qk_norm_rope(q_gate, self.rope.cos_cached):
      q, k, gate = fused_qk_norm_rope(
        q_gate, k, positions, self.rope.cos_cached, self.rope.sin_cached,
        self.q_norm.weight, self.k_norm.weight, self.q_norm.eps,
      )
    else:
      q, gate = torch.chunk(q_gate, 2, dim=-1)
      gate = gate.reshape(seq_len, -1)
      q = self.q_norm(q)
      k = self.k_norm(k)
      q, k = self.rope(positions, q, k)

    out = paged_attention(
      q, k, v, cache.k_cache[self.layer_id], cache.v_cache[self.layer_id],
      batch,
    )
    return self.o_proj(mul_sigmoid(out.reshape(seq_len, -1), gate))
