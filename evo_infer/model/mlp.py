from torch import nn

from ..ops.activation import silu_and_mul

class MLP(nn.Module):
  def __init__(self, params):
    super().__init__()
    m = params.model
    self.gate_proj = nn.Linear(m.hidden_size, m.intermediate_size, bias=False)
    self.up_proj   = nn.Linear(m.hidden_size, m.intermediate_size, bias=False)
    self.down_proj = nn.Linear(m.intermediate_size, m.hidden_size, bias=False)

  def forward(self, x):
    return self.down_proj(silu_and_mul(self.gate_proj(x), self.up_proj(x)))
