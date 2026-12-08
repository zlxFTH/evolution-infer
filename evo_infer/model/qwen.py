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
      self.model = QwenModel(params.model, params.runtime.chunked_gdn)
      self.lm_head = nn.Linear(
        params.model.hidden_size, params.model.vocab_size, bias=False,
      )
    finally:
      torch.set_default_dtype(prev)

    self.eval()

  def forward(
    self, positions, input_ids, cache, last_only, hidden_layers, batch_ctx,
  ):
    hidden, selected = self.model(
      positions, input_ids, cache, hidden_layers, batch_ctx,
    )
    if not last_only:
      logits = self.lm_head(hidden)
    elif batch_ctx is not None:
      last = [end - 1 for end in batch_ctx.q_offsets[1:]]
      logits = self.lm_head(hidden[last])
    else:
      logits = self.lm_head(hidden[-1:])
    return logits, hidden, selected

def load_qwen(path, params):
  with torch.device(params.runtime.device):
    model = Qwen(params)
  load_model(model, str(path))
  return model
