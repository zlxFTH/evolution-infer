import torch
from torch import nn
import torch.nn.functional as F

from ..params import Model

class RMSNorm(nn.Module):
  def __init__(self, dim: int | None = None, eps: float | None = None):
    super().__init__()

    m = Model()
    self.eps = eps if eps is not None else m.rms_norm_eps
    dim = dim or m.hidden_size
    self.weight = nn.Parameter(torch.zeros(dim)) # 支持多维度

  def forward(self, x: torch.Tensor):
    xx = x.float()
    rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return (xx * rms * (1.0 + self.weight.float())).to(x.dtype)

class RMSNormGated(nn.Module):
  def __init__(self, dim: int, eps: float | None = None):
    super().__init__()

    self.eps = eps if eps is not None else Model().rms_norm_eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor, gate: torch.Tensor):
    xx = x.float()
    rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    out = (xx * rms).to(x.dtype) * self.weight
    return (out * F.silu(gate.float())).to(x.dtype)
