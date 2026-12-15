import torch
from torch import nn

from ..ops.norm import rms_norm, rms_norm_gated

class RMSNorm(nn.Module):
  def __init__(self, dim, eps):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros(dim))
    self.eps    = eps

  def forward(self, x):
    return rms_norm(x, self.weight, self.eps)

class RMSNormGated(nn.Module):
  def __init__(self, dim, eps):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps    = eps

  def forward(self, x, gate):
    return rms_norm_gated(x, gate, self.weight, self.eps)
