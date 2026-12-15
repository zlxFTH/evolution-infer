from torch import nn

from ..ops.activation import silu_and_mul

class MLP(nn.Module):
  def __init__(self, params):
    super().__init__()
    m = params.model
    self.gate_up_proj = nn.Linear(
      m.hidden_size, 2 * m.intermediate_size, bias=False,
    )
    self.down_proj    = nn.Linear(
      m.intermediate_size, m.hidden_size, bias=False,
    )

  def forward(self, x):
    gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
    return self.down_proj(silu_and_mul(gate, up))
