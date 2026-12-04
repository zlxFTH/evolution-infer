import torch
from torch import nn
import torch.nn.functional as F

from . import constant

class MLP(nn.Module):
  def __init__(self):
    super().__init__()

    self.gate_proj = nn.Linear(
      constant.hidden_size, constant.intermediate_size, bias=False,
    )
    self.up_proj = nn.Linear(
      constant.hidden_size, constant.intermediate_size, bias=False,
    )
    self.down_proj = nn.Linear(
      constant.intermediate_size, constant.hidden_size, bias=False,
    )

  def forward(self, x: torch.Tensor):
    # SwiGLU: down(silu(gate(x)) * up(x))
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
