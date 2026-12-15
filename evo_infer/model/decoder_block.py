from torch import nn

from ..ops.norm import fused_add_rms_norm
from .attention import Attention
from .linear_attention import LinearAttention
from .mlp import MLP
from ..utils.norm import RMSNorm

class DecoderBlock(nn.Module):
  def __init__(self, id, params, rope):
    super().__init__()
    m = params.model
    self.is_full = m.is_full(id)
    if self.is_full:
      self.self_attn = Attention(id, params, rope)
    else:
      self.linear_attn = LinearAttention(id, params)
    self.mlp = MLP(params)
    self.input_layernorm          = RMSNorm(m.hidden_size, m.rms_norm_eps)
    self.post_attention_layernorm = RMSNorm(m.hidden_size, m.rms_norm_eps)

  def forward(self, x, res, cache, ctx):
    norm = self.input_layernorm
    if res is None:
      res = x
      x   = norm(x)
    else:
      x, res = fused_add_rms_norm(x, res, norm.weight, norm.eps)
    if self.is_full:
      x = self.self_attn(x, cache, ctx)
    else:
      x = self.linear_attn(x, cache, ctx)
    norm   = self.post_attention_layernorm
    x, res = fused_add_rms_norm(x, res, norm.weight, norm.eps)
    return self.mlp(x), res
