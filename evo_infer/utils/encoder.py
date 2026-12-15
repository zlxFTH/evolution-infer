from torch import nn

from ..params import RMS_NORM_EPS
from .norm import RMSNorm

class FeatureEncoder(nn.Module):
  def __init__(self, params, d):
    super().__init__()

    d_model    = params.model.hidden_size
    num_layers = len(params.model.selected_hidden_layers)

    self.norms = nn.ModuleList(
      RMSNorm(d_model, RMS_NORM_EPS) for _ in range(num_layers)
    )
    self.projs = nn.ModuleList(
      nn.Linear(d_model, d, bias=False) for _ in range(num_layers)
    )
    self.out_norm = RMSNorm(d, RMS_NORM_EPS)

  # hidden: list[(n, d_model)] * num_layers -> (n, d)
  def forward(self, hidden):
    x = sum(
      proj(norm(h)) for proj, norm, h in zip(self.projs, self.norms, hidden)
    )
    return self.out_norm(x)
