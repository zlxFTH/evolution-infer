import torch
from torch import nn
import torch.nn.functional as F

from ..model.norm import RMSNorm

HIDDEN_LAYERS = (3, 19, 47, 63)
MIN_COPY = 5
ROPE_BASE = 1000.0

def apply_rope(x, positions, base=ROPE_BASE):
  half = x.size(-1) // 2
  freq = torch.arange(half, device=x.device, dtype=torch.float32) / half
  ang = positions.to(torch.float32)[..., None] / (base ** freq)
  cos, sin = ang.cos(), ang.sin()
  x0, x1 = x[..., 0::2].float(), x[..., 1::2].float()
  out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
  return out.flatten(-2).to(x.dtype)

class GatedMLP(nn.Module):
  def __init__(self, in_dim, hidden_dim, out_dim):
    super().__init__()

    self.norm = RMSNorm(in_dim)
    self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
    self.up   = nn.Linear(in_dim, hidden_dim, bias=False)
    self.down = nn.Linear(hidden_dim, out_dim, bias=False)

  def forward(self, x):
    z = self.norm(x)
    return self.down(F.silu(self.gate(z)) * self.up(z))

class FeatureEncoder(nn.Module):
  def __init__(self, d_model, d):
    super().__init__()

    self.proj_norms = nn.ModuleList(
      RMSNorm(d_model)
      for _ in HIDDEN_LAYERS
    )
    self.projs = nn.ModuleList(
      nn.Linear(d_model, d, bias=False)
      for _ in HIDDEN_LAYERS
    )
    self.out_norm = RMSNorm(d)

  def forward(self, hidden):
    x = sum(
      proj(norm(h))
      for proj, norm, h in zip(self.projs, self.proj_norms, hidden)
    )
    return self.out_norm(x)
