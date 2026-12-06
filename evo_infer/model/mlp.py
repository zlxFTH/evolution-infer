from torch import nn

from ..ops.activation import silu_and_mul
from ..params import Model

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
