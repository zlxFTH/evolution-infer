import torch.nn.functional as F
from torch import nn

from ..ops.activation import silu_and_mul
from ..params import Model
from .norm import RMSNorm

class MLP(nn.Module):
  def __init__(self, cfg=None):
    super().__init__()

    m = cfg or Model()
    self.gate_proj = nn.Linear(
      m.hidden_size, m.intermediate_size, bias=False,
    )
    self.up_proj = nn.Linear(
      m.hidden_size, m.intermediate_size, bias=False,
    )
    self.down_proj = nn.Linear(
      m.intermediate_size, m.hidden_size, bias=False,
    )

  def forward(self, x):
    # SwiGLU: down(silu(gate(x)) * up(x))
    return self.down_proj(silu_and_mul(self.gate_proj(x), self.up_proj(x)))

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
