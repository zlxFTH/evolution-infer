import torch
from torch import nn
import torch.nn.functional as F

from ..params import Model
from .session import CopyGenSession

def mlp(in_dim, mid_dim, out_dim, dropout):
  return nn.Sequential(
    nn.Linear(in_dim, mid_dim),
    nn.GELU(),
    nn.Dropout(dropout),
    nn.Linear(mid_dim, out_dim),
  )

class CopyGenHeads(nn.Module):
  need_final_hidden = True

  def __init__(self, dim=None, dropout=0.1):
    super().__init__()
    if dim is None:
      dim = Model().hidden_size
    in_dim = dim + 1
    self.ln = nn.LayerNorm(in_dim)
    self.trigger_head = mlp(in_dim, dim, 2, dropout)
    self.length_head = mlp(in_dim, dim, 1, dropout)

  def features(self, hidden, match_len):
    hidden = hidden.to(self.ln.weight.dtype)
    m = torch.as_tensor(
      match_len, device=hidden.device, dtype=torch.float32,
    ).log1p()
    m = m.expand(hidden.shape[:-1]).unsqueeze(-1).to(hidden.dtype)
    return self.ln(torch.cat((hidden, m), dim=-1))

  def log_length(self, feat):
    return F.softplus(self.length_head(feat).float())

  def forward(self, hidden, match_len):
    feat = self.features(hidden, match_len)
    return self.trigger_head(feat), self.log_length(feat)

  def new_session(
    self, prompt_ids, max_new_tokens=None, cot_end_ids=(),
    trigger_threshold=0.5,
  ):
    return CopyGenSession(
      self, prompt_ids, cot_end_ids=cot_end_ids,
      trigger_threshold=trigger_threshold,
    )
