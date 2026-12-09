import torch
import torch.nn.functional as F
from torch import nn

from ..utils.mlp import GatedMLP
from ..utils.norm import RMS_NORM_EPS, RMSNorm
from ..ops.rope import ROPE_BASE, apply_interleaved_rope

class DraftBlock(nn.Module):
  def __init__(self, draft_dim, num_heads):
    super().__init__()
    assert draft_dim % num_heads == 0 and (draft_dim // num_heads) % 2 == 0
    self.num_heads = num_heads
    self.head_dim = draft_dim // num_heads
    self.attn_norm = RMSNorm(draft_dim, RMS_NORM_EPS)
    self.q_proj = nn.Linear(draft_dim, draft_dim, bias=False)
    self.k_proj = nn.Linear(draft_dim, draft_dim, bias=False)
    self.v_proj = nn.Linear(draft_dim, draft_dim, bias=False)
    self.attn_out = nn.Linear(draft_dim, draft_dim, bias=False)
    self.ffn = GatedMLP(draft_dim, draft_dim, draft_dim)

  def project_kv(self, ctx, positions):
    h = self.attn_norm(ctx)
    shape = (*ctx.shape[:-1], self.num_heads, self.head_dim)
    k = apply_interleaved_rope(
      self.k_proj(h).view(shape), positions[..., None], ROPE_BASE,
    )
    v = self.v_proj(h).view(shape)
    return k, v

  def forward(self, x, pos, ctx_kv, attn_mask):
    b, s, d = x.shape
    nh, hd = self.num_heads, self.head_dim
    h = self.attn_norm(x)
    q = apply_interleaved_rope(
      self.q_proj(h).view(b, s, nh, hd), pos[..., None], ROPE_BASE,
    )
    k_blk = apply_interleaved_rope(
      self.k_proj(h).view(b, s, nh, hd), pos[..., None], ROPE_BASE,
    )
    v_blk = self.v_proj(h).view(b, s, nh, hd)
    k_ctx, v_ctx = ctx_kv
    k = torch.cat((k_ctx, k_blk), dim=1).transpose(1, 2)
    v = torch.cat((v_ctx, v_blk), dim=1).transpose(1, 2)
    out = F.scaled_dot_product_attention(
      q.transpose(1, 2), k, v, attn_mask=attn_mask,
    )
    x = x + self.attn_out(out.transpose(1, 2).reshape(b, s, d))
    return x + self.ffn(x)

class LowRankMarkovHead(nn.Module):
  def __init__(self, vocab_size, draft_dim, markov_rank, markov_type):
    super().__init__()
    assert markov_type in ("vanilla", "gated", "rnn")
    self.markov_type = markov_type
    self.w1 = nn.Embedding(vocab_size, markov_rank)
    self.w2 = nn.Linear(markov_rank, vocab_size, bias=False)
    if markov_type == "gated":
      self.gate = nn.Linear(draft_dim, markov_rank, bias=False)
    elif markov_type == "rnn":
      self.recur = nn.Linear(markov_rank, markov_rank, bias=False)

  def features(self, h, prev_tokens):
    emb = self.w1(prev_tokens)
    if self.markov_type == "vanilla":
      return emb
    if self.markov_type == "gated":
      return self.gate(h).sigmoid() * emb
    states, state = [], None
    for emb_k in emb.unbind(1):
      state = (emb_k if state is None else emb_k + self.recur(state)).tanh()
      states.append(state)
    return torch.stack(states, dim=1)

  def step(self, h_k, prev_tok, state):
    emb = self.w1(prev_tok)
    if self.markov_type == "vanilla":
      m_k = emb
    elif self.markov_type == "gated":
      m_k = self.gate(h_k).sigmoid() * emb
    else:
      state = (emb if state is None else emb + self.recur(state)).tanh()
      m_k = state
    return self.w2(m_k), m_k, state

class ConfidenceHead(nn.Module):
  def __init__(self, draft_dim, markov_rank, block_size):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(draft_dim + markov_rank, draft_dim),
      nn.GELU(),
      nn.Linear(draft_dim, 1),
    )
    self.register_buffer("temps", torch.ones(block_size))

  def logits(self, h, m):
    return self.net(torch.cat((h, m), dim=-1)).squeeze(-1).float()

  def forward(self, h, m, calibrated):
    z = self.logits(h, m)
    if calibrated:
      z = z / self.temps[:z.size(1)].to(z.device)
    return z.sigmoid()
