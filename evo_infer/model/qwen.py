import torch
from torch import nn

from .load import load_model
from .qwen_model import QwenModel

class Qwen(nn.Module):
  def __init__(self, params):
    super().__init__()

    self.params = params

    prev = torch.get_default_dtype()
    torch.set_default_dtype(params.runtime.dtype)
    try:
      self.model = QwenModel(params)
      self.lm_head = nn.Linear(
        params.model.hidden_size, params.model.vocab_size, bias=False,
      )
    finally:
      torch.set_default_dtype(prev)

    self.eval()

  def forward(self, ctx, cache, last_only):
    final_hidden, selected_hidden = self.model(ctx, cache)
    if last_only and ctx.gdn.max_len > 1:
      last   = final_hidden[ctx.gdn.offsets[1:].long() - 1]
      logits = self.lm_head(last)
    else:
      logits = self.lm_head(final_hidden)
    return logits, final_hidden, selected_hidden

def load_qwen(path, params):
  with torch.device(params.runtime.device):
    model = Qwen(params)
  load_model(model, str(path))
  for layer in model.model.layers:
    if not layer.is_full:
      layer.linear_attn.prepare()
  return model
