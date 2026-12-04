import torch
from torch import nn

class MarkovHead(nn.Module):
  def __init__(self, draft_dim: int, markov_rank: int):
    super().__init__()
    self.in_proj = nn.Linear(2 * draft_dim, markov_rank)
    self.recur = nn.Linear(markov_rank, markov_rank, bias=False)
    self.out_proj = nn.Linear(markov_rank, draft_dim, bias=False)

  def forward(self, h, prev_emb, state=None):
    update = self.in_proj(torch.cat((h, prev_emb), dim=-1))
    state = (update if state is None else update + self.recur(state)).tanh()
    return h + self.out_proj(state), state

class ConfidenceHead(nn.Module):
  def __init__(self, draft_dim: int):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(draft_dim, draft_dim), nn.GELU(), nn.Linear(draft_dim, 1),
    )

  def forward(self, h: torch.Tensor) -> torch.Tensor:
    return self.net(h).squeeze(-1).float().sigmoid()
