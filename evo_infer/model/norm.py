import torch
from torch import nn

from ..ops.norm import rms_norm, rms_norm_gated
from ..params import Model

class RMSNorm(nn.Module):
  def __init__(self, dim=None, eps=None):
    super().__init__()

    m = Model()
    self.eps = eps if eps is not None else m.rms_norm_eps
    dim = dim or m.hidden_size
    self.weight = nn.Parameter(torch.zeros(dim)) # 支持多维度

  def forward(self, x):
    return rms_norm(x, self.weight, self.eps)

class RMSNormGated(nn.Module):
  def __init__(self, dim, eps=None):
    super().__init__()

    self.eps = eps if eps is not None else Model().rms_norm_eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x, gate):
    return rms_norm_gated(x, gate, self.weight, self.eps)
