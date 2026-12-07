from torch import nn

from ..model.norm import RMSNorm

HIDDEN_LAYERS = (3, 19, 47, 63)
MIN_COPY = 5

class FeatureEncoder(nn.Module):
  hidden_layers = HIDDEN_LAYERS

  def __init__(self, d_model, d):
    super().__init__()

    self.proj_norms = nn.ModuleList(
      RMSNorm(d_model)
      for _ in self.hidden_layers
    )
    self.projs = nn.ModuleList(
      nn.Linear(d_model, d, bias=False)
      for _ in self.hidden_layers
    )
    self.out_norm = RMSNorm(d)

  def forward(self, hidden):
    x = sum(
      proj(norm(h))
      for proj, norm, h in zip(self.projs, self.proj_norms, hidden)
    )
    return self.out_norm(x)
