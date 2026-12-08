import torch
from torch import nn

from ..model.norm import RMS_NORM_EPS, RMSNorm

HIDDEN_LAYERS = (3, 19, 47, 63)
MIN_COPY = 5

class FeatureEncoder(nn.Module):
  hidden_layers = HIDDEN_LAYERS

  def __init__(self, d_model, d):
    super().__init__()
    self.proj_norms = nn.ModuleList(
      RMSNorm(d_model, RMS_NORM_EPS) for _ in self.hidden_layers
    )
    self.projs = nn.ModuleList(
      nn.Linear(d_model, d, bias=False) for _ in self.hidden_layers
    )
    self.out_norm = RMSNorm(d, RMS_NORM_EPS)

  def forward(self, hidden):
    x = sum(
      proj(norm(h))
      for proj, norm, h in zip(self.projs, self.proj_norms, hidden)
    )
    return self.out_norm(x)

class HiddenFusion(nn.Module):
  def __init__(self, d_model, draft_dim, num_layers):
    super().__init__()
    self.norms = nn.ModuleList(
      RMSNorm(d_model, RMS_NORM_EPS) for _ in range(num_layers)
    )
    self.projs = nn.ModuleList(
      nn.Linear(d_model, draft_dim, bias=False) for _ in range(num_layers)
    )
    self.out_norm = RMSNorm(draft_dim, RMS_NORM_EPS)

  def forward(self, hiddens):
    fused = sum(
      proj(norm(h))
      for h, norm, proj in zip(hiddens, self.norms, self.projs)
    )
    return self.out_norm(fused)

class Anchors:
  def __init__(self, x, anchors):
    self.visible, self.left, self.right = x.new_tensor(
      anchors, dtype=torch.long,
    ).reshape(-1, 3).T
    self.positive = self.left >= 0

  def ends(self):
    return (
      self.visible[self.positive], self.left[self.positive],
      self.right[self.positive],
    )
