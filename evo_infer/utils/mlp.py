import torch.nn.functional as F
from torch import nn

from .norm import RMS_NORM_EPS, RMSNorm

class GatedMLP(nn.Module):
  def __init__(self, in_dim, hidden_dim, out_dim):
    super().__init__()
    self.norm = RMSNorm(in_dim, RMS_NORM_EPS)
    self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
    self.up   = nn.Linear(in_dim, hidden_dim, bias=False)
    self.down = nn.Linear(hidden_dim, out_dim, bias=False)

  def forward(self, x):
    z = self.norm(x)
    return self.down(F.silu(self.gate(z)) * self.up(z))
