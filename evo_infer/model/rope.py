import torch
from torch import nn

class RoPE(nn.Module):
  def __init__(self, params):
    super().__init__()
    m = params.model
    inv_freq = 1.0 / (m.base ** (
      torch.arange(0, m.rotary_dim, 2, dtype=torch.float32) / m.rotary_dim
    ))
    t = torch.arange(params.runtime.max_tot_tokens, dtype=torch.float32)
    freq = torch.outer(t, inv_freq)
    emb = torch.cat((freq, freq), dim=-1)

    # persistent=False 不存进权重文件
    self.register_buffer("cos_cached", emb.cos(), persistent=False)
    self.register_buffer("sin_cached", emb.sin(), persistent=False)
