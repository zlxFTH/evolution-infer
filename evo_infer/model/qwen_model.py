from torch import nn

from .decoder_block import DecoderBlock
from .rope import RoPE
from ..utils.norm import RMSNorm

class QwenModel(nn.Module):
  def __init__(self, params):
    super().__init__()
    m = params.model
    assert all(0 <= i < m.num_layers for i in m.selected_hidden_layers)
    self.params = params
    self.embed_tokens = nn.Embedding(m.vocab_size, m.hidden_size)
    rope = RoPE(params)
    self.layers = nn.ModuleList(
      [DecoderBlock(i, params, rope) for i in range(m.num_layers)]
    )
    self.norm = RMSNorm(m.hidden_size, m.rms_norm_eps)

  def forward(self, ctx, cache):
    m      = self.params.model
    x      = self.embed_tokens(ctx.tokens)
    layers = m.selected_hidden_layers if ctx.need_hidden else ()
    selected = {}
    for i, layer in enumerate(self.layers):
      x = layer(x, cache, ctx)
      if i in layers:
        selected[i] = x
    x = self.norm(x)
    return x, tuple(selected[i] for i in layers)
