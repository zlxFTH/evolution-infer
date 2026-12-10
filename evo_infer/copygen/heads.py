import torch
from torch import nn
import torch.nn.functional as F

def _mlp(in_dim, mid_dim, out_dim, dropout):
  return nn.Sequential(
    nn.Linear(in_dim, mid_dim),
    nn.GELU(),
    nn.Dropout(dropout),
    nn.Linear(mid_dim, out_dim),
  )

class CopyGenHeads(nn.Module):
  def __init__(self, params):
    super().__init__()
    dim     = params.model.hidden_size
    in_dim  = dim + 1
    dropout = params.copygen.dropout

    self.params       = params
    self.ln           = nn.LayerNorm(in_dim)
    self.trigger_head = _mlp(in_dim, dim, 2, dropout)
    self.length_head  = _mlp(in_dim, dim, 1, dropout)

  def features(self, hidden, match_len):
    hidden = hidden.to(self.ln.weight.dtype)
    m      = torch.as_tensor(
      match_len, device=hidden.device, dtype=torch.float32,
    ).log1p()
    m      = m.expand(hidden.shape[:-1]).unsqueeze(-1).to(hidden.dtype)
    return self.ln(torch.cat((hidden, m), dim=-1))

  def log_length(self, feat):
    return F.softplus(self.length_head(feat).float())

  def forward(self, hidden, match_len):
    feat = self.features(hidden, match_len)
    return self.trigger_head(feat), self.log_length(feat)

  def loss(self, hidden, match_len, copy_len):
    cfg      = self.params.copygen
    min_copy = self.params.spec.min_copy
    feat     = self.features(hidden, match_len)
    copy     = (match_len >= cfg.min_match) & (copy_len >= min_copy)
    logits   = self.trigger_head(feat).float()
    trig     = (
      F.cross_entropy(logits, copy.long()) if len(match_len) else logits.sum()
    )
    length   = (
      F.smooth_l1_loss(
        self.log_length(feat[copy]).squeeze(-1),
        copy_len[copy].float().log(),
        beta=1.0,
      )
      if copy.any() else trig.new_zeros(())
    )
    return trig, length
