import torch
from torch import nn

from .norm import RMS_NORM_EPS, RMSNorm

HIDDEN_LAYERS = (3, 19, 47, 63)
MIN_COPY = 5

class FeatureEncoder(nn.Module):
  def __init__(self, params, d):
    super().__init__()
    d_model = params.model.hidden_size
    n_layers = len(params.spec.hidden_layers)
    self.norms = nn.ModuleList(
      RMSNorm(d_model, RMS_NORM_EPS) for _ in range(n_layers)
    )
    self.projs = nn.ModuleList(
      nn.Linear(d_model, d, bias=False) for _ in range(n_layers)
    )
    self.out_norm = RMSNorm(d, RMS_NORM_EPS)

  def forward(self, hidden):
    x = sum(
      proj(norm(h)) for proj, norm, h in zip(self.projs, self.norms, hidden)
    )
    return self.out_norm(x)

class Labels:
  def __init__(self, x, labels):
    self.t, self.l, self.r = x.new_tensor(
      labels, dtype=torch.long,
    ).reshape(-1, 3).T
    self.positive = self.l >= 0
