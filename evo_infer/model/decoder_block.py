from torch import nn

from ..ops.norm import fused_add_rms_norm
from .attention import Attention
from .linear_attention import LinearAttention
from .mlp import MLP
from ..utils.norm import RMSNorm

class DecoderBlock(nn.Module):
  def __init__(self, id, params):
    super().__init__()
    m = params.model
    self.is_full = (id % m.block == 3)
    if self.is_full:
      self.self_attn = Attention(id, params)
    else:
      self.linear_attn = LinearAttention(id, params)
    self.mlp = MLP(params)
    self.input_layernorm = RMSNorm(m.hidden_size, m.rms_norm_eps)
    self.post_attention_layernorm = RMSNorm(m.hidden_size, m.rms_norm_eps)

  def forward(self, positions, x, cache, batch_ctx):
    res = x
    x = self.input_layernorm(x)
    if self.is_full:
      x = self.self_attn(positions, x, cache, batch_ctx)
    else:
      x = self.linear_attn(x, cache, batch_ctx)
    x, res = fused_add_rms_norm(
      x, res, self.post_attention_layernorm.weight,
      self.post_attention_layernorm.eps,
    )
    x = self.mlp(x)
    return res + x
