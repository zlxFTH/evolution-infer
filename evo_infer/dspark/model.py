from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..model.mlp import GatedMLP
from ..model.norm import RMSNorm

HIDDEN_LAYERS = (3, 19, 47, 63)

@dataclass(slots=True)
class DSparkConfig:
  block_size: int = 8
  num_layers: int = 2
  hidden_size: int = 5120
  draft_dim: int = 512
  num_heads: int = 8
  markov_rank: int = 128
  vocab_size: int = 248320
  hidden_layers: tuple[int, ...] = HIDDEN_LAYERS
  loss_decay_gamma: float = 4.0
  tv_weight: float = 1.0
  conf_weight: float = 1.0

class HiddenFusion(nn.Module):
  def __init__(self, d_model, draft_dim, num_layers):
    super().__init__()
    self.norms = nn.ModuleList(RMSNorm(d_model) for _ in range(num_layers))
    self.projs = nn.ModuleList(
      nn.Linear(d_model, draft_dim, bias=False) for _ in range(num_layers)
    )
    self.out_norm = RMSNorm(draft_dim)

  def forward(self, hiddens):
    fused = sum(
      proj(norm(h))
      for h, norm, proj in zip(hiddens, self.norms, self.projs)
    )
    return self.out_norm(fused)

class DraftBlock(nn.Module):
  def __init__(self, draft_dim, num_heads):
    super().__init__()
    self.num_heads = num_heads
    self.attn_norm = RMSNorm(draft_dim)
    self.qkv = nn.Linear(draft_dim, 3 * draft_dim, bias=False)
    self.attn_out = nn.Linear(draft_dim, draft_dim, bias=False)
    self.ffn = GatedMLP(draft_dim, draft_dim, draft_dim)

  def forward(self, x):
    b, length, d = x.shape
    qkv = self.qkv(self.attn_norm(x)).view(b, length, 3, self.num_heads, -1)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    x = x + self.attn_out(attn.transpose(1, 2).reshape(b, length, d))
    return x + self.ffn(x)

class ParallelBackbone(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.pos_emb = nn.Parameter(torch.empty(cfg.block_size, cfg.draft_dim))
    nn.init.normal_(self.pos_emb, std=cfg.draft_dim ** -0.5)
    self.fusion = HiddenFusion(
      cfg.hidden_size, cfg.draft_dim, len(cfg.hidden_layers),
    )
    self.layers = nn.Sequential(*(
      DraftBlock(cfg.draft_dim, cfg.num_heads) for _ in range(cfg.num_layers)
    ))

  def forward(self, anchor_hiddens, anchor_emb):
    context = self.fusion(anchor_hiddens) + anchor_emb
    return self.layers(context[:, None, :] + self.pos_emb)

class MarkovHead(nn.Module):
  def __init__(self, draft_dim, markov_rank):
    super().__init__()
    self.in_proj = nn.Linear(2 * draft_dim, markov_rank)
    self.recur = nn.Linear(markov_rank, markov_rank, bias=False)
    self.out_proj = nn.Linear(markov_rank, draft_dim, bias=False)

  def forward(self, h, prev_emb, state=None):
    update = self.in_proj(torch.cat((h, prev_emb), dim=-1))
    state = (update if state is None else update + self.recur(state)).tanh()
    return h + self.out_proj(state), state

class ConfidenceHead(nn.Module):
  def __init__(self, draft_dim):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(draft_dim, draft_dim), nn.GELU(), nn.Linear(draft_dim, 1),
    )

  def forward(self, h):
    return self.net(h).squeeze(-1).float().sigmoid()

class DSparkModel(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.draft_dim)
    self.backbone = ParallelBackbone(cfg)
    self.markov = MarkovHead(cfg.draft_dim, cfg.markov_rank)
    self.conf_head = ConfidenceHead(cfg.draft_dim)
    self.to_target = nn.Linear(cfg.draft_dim, cfg.hidden_size, bias=False)

  def forward_train(
    self, anchor_hiddens, anchor_tokens, target_tokens, lm_head,
  ):
    prev_tokens = torch.cat((anchor_tokens[:, None], target_tokens[:, :-1]), 1)
    h = self.backbone(anchor_hiddens, self.tok_emb(anchor_tokens))
    prev_embs = self.tok_emb(prev_tokens)
    outputs, state = [], None
    for h_k, prev_emb in zip(h.unbind(1), prev_embs.unbind(1)):
      u, state = self.markov(h_k, prev_emb, state)
      outputs.append(u)
    logits = lm_head(self.to_target(torch.stack(outputs, 1)))
    return logits, self.conf_head(h)

  @torch.inference_mode()
  def draft(self, anchor_hiddens, anchor_tokens, lm_head):
    prev_emb = self.tok_emb(anchor_tokens)
    h = self.backbone(anchor_hiddens, prev_emb)
    tokens, state = [], None
    for h_k in h.unbind(1):
      u, state = self.markov(h_k, prev_emb, state)
      picks = lm_head(self.to_target(u)).argmax(dim=-1)
      tokens.append(picks)
      prev_emb = self.tok_emb(picks)
    return torch.stack(tokens, 1).tolist(), self.conf_head(h)
