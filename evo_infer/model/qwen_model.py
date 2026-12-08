from torch import nn

from .decoder_block import DecoderBlock
from .norm import RMSNorm

class QwenModel(nn.Module):
  def __init__(self, cfg, chunked_gdn):
    super().__init__()
    self.cfg = cfg
    self.embed_tokens = nn.Embedding(
      self.cfg.vocab_size, self.cfg.hidden_size,
    )
    self.layers = nn.ModuleList(
      [DecoderBlock(i, self.cfg, chunked_gdn)
       for i in range(self.cfg.num_hidden_layers)]
    )
    self.norm = RMSNorm(self.cfg.hidden_size, self.cfg.rms_norm_eps)

  def forward(self, positions, input_ids, cache, hidden_layers, batch_ctx):
    x = self.embed_tokens(input_ids)
    selected = {}
    for i, layer in enumerate(self.layers):
      x = layer(positions, x, cache, batch_ctx)
      if i in hidden_layers:
        selected[i] = x
    x = self.norm(x)
    return x, tuple(selected[i] for i in hidden_layers)
