import torch
from torch import nn

from .attention import Attention
from .linear_attention import LinearAttention
from .load import load_model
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
    return (
      (x, tuple(selected[i] for i in hidden_layers)) if hidden_layers else x
    )

class Qwen(nn.Module):
  def __init__(self, params):
    super().__init__()

    self.params = params
    self.cfg    = params.model
    prev = torch.get_default_dtype()
    torch.set_default_dtype(params.runtime.dtype)
    try:
      self.model = QwenModel(self.cfg, params.runtime.chunked_gdn)
      self.lm_head = nn.Linear(
        self.cfg.hidden_size, self.cfg.vocab_size, bias=False,
      )
    finally:
      torch.set_default_dtype(prev)
    self.eval()

  @classmethod
  def from_pretrained(cls, path, params):
    with torch.device(params.runtime.device):
      model = cls(params)
    load_model(model, str(path))
    return model

  def forward(
    self, positions, input_ids, cache, return_hidden, logits_to_keep,
    hidden_layers, batch_ctx,
  ):
    hidden = self.model(
      positions, input_ids, cache, hidden_layers, batch_ctx,
    )
    if hidden_layers:
      hidden, selected = hidden
    if batch_ctx is not None and logits_to_keep == 1:
      last = [end - 1 for end in batch_ctx.q_offsets[1:]]
      logits = self.lm_head(hidden[last])
    else:
      logits = self.lm_head(
        hidden[-logits_to_keep:] if logits_to_keep else hidden,
      )
    if hidden_layers and return_hidden:
      return logits, hidden, selected
    if hidden_layers:
      return logits, selected
    return (logits, hidden) if return_hidden else logits
