import torch

from ..utils.index import candidate_batch, candidate_batch_cpu

class Labels:
  def __init__(self, x, labels):
    self.t, self.l, self.r = x.new_tensor(
      labels, dtype=torch.long,
    ).reshape(-1, 3).T
    self.positive = self.l >= 0
