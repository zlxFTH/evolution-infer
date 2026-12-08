import torch
from torch import nn

from ..ops.attention import paged_attention
from .norm import RMSNorm
from .rope import RoPE

class Attention(nn.Module):
  def __init__(self, layer_id, params):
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
    self.rope = RoPE(params)

  def forward(self, positions, x, cache, batch_ctx):
    m = self.params.model
    seq_len = x.shape[0]

    q, gate = torch.chunk(
      self.q_proj(x).view(seq_len, m.num_heads, m.head_dim * 2), 2, dim=-1,
    )
    gate = gate.reshape(seq_len, -1)
    k = self.k_proj(x).view(seq_len, m.num_kv_heads, m.head_dim)
    v = self.v_proj(x).view(seq_len, m.num_kv_heads, m.head_dim)

    q = self.q_norm(q)
    k = self.k_norm(k)
    q, k = self.rope(positions, q, k)

    out = paged_attention(
      q, k, v, cache.k_cache[self.layer_id], cache.v_cache[self.layer_id],
      batch_ctx, backend=self.params.runtime.attn_backend,
    )
    return self.o_proj(out.reshape(seq_len, -1) * torch.sigmoid(gate))
