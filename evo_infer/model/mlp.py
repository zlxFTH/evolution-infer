import torch
from torch import nn
import torch.nn.functional as F

from ..params import Model

class MLP(nn.Module):
  def __init__(self, cfg: Model | None = None):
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

  def forward(self, x: torch.Tensor):
    # SwiGLU: down(silu(gate(x)) * up(x))
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
