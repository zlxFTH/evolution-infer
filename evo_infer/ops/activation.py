import torch.nn.functional as F

def silu_and_mul(gate, up):
  return F.silu(gate) * up
