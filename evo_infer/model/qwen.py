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

  def forward(self, positions, input_ids, cache, last_only, batch_ctx):
    hidden, selected = self.model(positions, input_ids, cache, batch_ctx)
    if last_only:
      last = [end - 1 for end in batch_ctx.q_offsets[1:]]
      logits = self.lm_head(hidden[last])
    else:
      logits = self.lm_head(hidden)
    return logits, hidden, selected

def load_qwen(path, params):
  with torch.device(params.runtime.device):
    model = Qwen(params)
  load_model(model, str(path))
  return model
