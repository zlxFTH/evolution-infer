from torch import nn

from .decoder_block import DecoderBlock
from ..utils.norm import RMSNorm

class QwenModel(nn.Module):
  def __init__(self, params):
    super().__init__()
    m = params.model
    layers = params.spec.hidden_layers
    assert all(0 <= i < m.num_hidden_layers for i in layers)
    self.params = params
    self.embed_tokens = nn.Embedding(m.vocab_size, m.hidden_size)
    self.layers = nn.ModuleList(
      [DecoderBlock(i, params) for i in range(m.num_hidden_layers)]
    )
    self.norm = RMSNorm(m.hidden_size)

  def forward(self, positions, input_ids, cache, batch_ctx):
    x      = self.embed_tokens(input_ids)
    layers = self.params.spec.hidden_layers if batch_ctx.need_selected else ()
    selected = {}
    for i, layer in enumerate(self.layers):
      x = layer(positions, x, cache, batch_ctx)
      if i in layers:
        selected[i] = x
    x = self.norm(x)
    return x, tuple(selected[i] for i in layers)
