from torch import nn

from .attention import Attention
from .linear_attention import LinearAttention
from .mlp import MLP
from .norm import RMSNorm

class DecoderBlock(nn.Module):
  def __init__(self, id, cfg, chunked_gdn):
    super().__init__()
    self.cfg = cfg
    self.is_full = (id % self.cfg.block == 3)
    if self.is_full:
      self.self_attn = Attention(id, self.cfg)
    else:
      self.linear_attn = LinearAttention(id, self.cfg, chunked_gdn)
    self.mlp = MLP(self.cfg)
    self.input_layernorm = RMSNorm(self.cfg.hidden_size, self.cfg.rms_norm_eps)
    self.post_attention_layernorm = RMSNorm(
      self.cfg.hidden_size, self.cfg.rms_norm_eps,
    )

  def forward(self, positions, x, cache, batch_ctx):
    res = x
    x = self.input_layernorm(x)
    if self.is_full:
      x = self.self_attn(positions, x, cache, batch_ctx)
    else:
      x = self.linear_attn(x, cache, batch_ctx)
    x = res + x
    res = x
    x = self.post_attention_layernorm(x)
    x = self.mlp(x)
    return res + x
