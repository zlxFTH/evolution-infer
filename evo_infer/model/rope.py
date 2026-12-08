import torch
from torch import nn

from ..ops.rope import apply_rope

class RoPE(nn.Module):
  def __init__(self, params):
    super().__init__()
    m = params.model
    inv_freq = 1.0 / (m.base ** (
      torch.arange(0, m.rotary_dim, 2, dtype=torch.float32) / m.rotary_dim
    ))
    t = torch.arange(m.max_positions, dtype=torch.float32)
    freq = torch.outer(t, inv_freq)
    emb = torch.cat((freq, freq), dim=-1)

    # persistent=False 不存进权重文件
    self.register_buffer("cos_cached", emb.cos(), persistent=False)
    self.register_buffer("sin_cached", emb.sin(), persistent=False)

  # positions: [seq_len]
  # q: [seq_len, num_heads, head_dim]
  # k: [seq_len, num_kv_heads, head_dim]
  def forward(self, positions, q, k):
    return apply_rope(
      q, k, self.cos_cached[positions], self.sin_cached[positions],
    )
