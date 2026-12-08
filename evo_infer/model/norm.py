import torch
from torch import nn

from ..ops.norm import rms_norm, rms_norm_gated

RMS_NORM_EPS = 1e-6

class RMSNorm(nn.Module):
  def __init__(self, dim, eps):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.zeros(dim))

  def forward(self, x):
    return rms_norm(x, self.weight, self.eps)

class RMSNormGated(nn.Module):
  def __init__(self, dim, eps):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x, gate):
    return rms_norm_gated(x, gate, self.weight, self.eps)
