import torch
from torch import nn

class MarkovHead(nn.Module):
  def __init__(self, params):
    super().__init__()
    m, d = params.model, params.dspark
    dim  = m.hidden_size

    self.in_proj = nn.Linear(dim, d.markov_rank, bias=False)
    self.gate    = nn.Linear(dim, d.markov_rank, bias=False)
    self.w2      = nn.Linear(d.markov_rank, m.vocab_size, bias=False)
    nn.init.normal_(self.w2.weight, std=1e-3)

class ConfHead(nn.Module):
  def __init__(self, params):
    super().__init__()
    m, d = params.model, params.dspark

    self.net = nn.Sequential(
      nn.Linear(m.hidden_size + d.markov_rank, d.head_hidden),
      nn.GELU(),
      nn.Linear(d.head_hidden, 1),
    )
    self.register_buffer("temps", torch.ones(d.normal_size))

  def logits(self, h, m):
    return self.net(torch.cat((h, m), dim=-1)).squeeze(-1).float()

  def forward(self, h, m):
    z = self.logits(h, m)
    return (z / self.temps[: z.size(1)]).sigmoid()

class VerifyHead(nn.Module):
  def __init__(self, params):
    super().__init__()
    m, d     = params.model, params.dspark
    dim, hid = m.hidden_size, d.head_hidden

    self.h_proj = nn.Linear(dim, hid, bias=False)
    self.e_proj = nn.Linear(dim, hid, bias=False)
    self.net    = nn.Sequential(
      nn.Linear(hid * 2 + 1, hid),
      nn.GELU(),
      nn.Linear(hid, 1),
    )

  def forward(self, h, tok_emb, dot_logit):
    feat = torch.cat(
      (self.h_proj(h), self.e_proj(tok_emb), dot_logit.to(h.dtype)),
      dim=-1,
    )
    return self.net(feat).squeeze(-1).float()
