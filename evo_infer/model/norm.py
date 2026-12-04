import torch
from torch import nn
import torch.nn.functional as F

from . import constant

class RMSNorm(nn.Module):
  def __init__(self, dim: int | None = None):
    super().__init__()

    if dim is None:
      dim = constant.hidden_size
    self.eps = constant.rms_norm_eps
    self.weight = nn.Parameter(torch.zeros(dim)) # 支持多维度

  def forward(self, x: torch.Tensor):
    xx = x.float()
    rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return (xx * rms * (1.0 + self.weight.float())).to(x.dtype)

class RMSNormGated(nn.Module):
  def __init__(self, dim: int):
    super().__init__()

    self.eps = constant.rms_norm_eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor, gate: torch.Tensor):
    xx = x.float()
    rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    out = (xx * rms).to(x.dtype) * self.weight
    return (out * F.silu(gate.float())).to(x.dtype)
