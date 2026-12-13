import torch
import torch.nn.functional as F
from torch import nn

from ..ops.rope import apply_interleaved_rope
from ..utils.mlp import GatedMLP
from ..utils.norm import RMSNorm

class DraftBlock(nn.Module):
  def __init__(self, d_model, num_heads, num_kv_heads, head_dim, rope_base):
    super().__init__()
    assert num_heads % num_kv_heads == 0 and head_dim % 2 == 0
    self.num_heads    = num_heads
    self.num_kv_heads = num_kv_heads
    self.head_dim     = head_dim
    self.rope_base    = rope_base
    q_dim  = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    self.attn_norm = RMSNorm(d_model)
    self.q_proj    = nn.Linear(d_model, q_dim, bias=False)
    self.k_proj    = nn.Linear(d_model, kv_dim, bias=False)
    self.v_proj    = nn.Linear(d_model, kv_dim, bias=False)
    self.attn_out  = nn.Linear(q_dim, d_model, bias=False)
    self.ffn       = GatedMLP(d_model, d_model, d_model)

  def project_kv(self, ctx, positions):
    h     = self.attn_norm(ctx)
    shape = (*ctx.shape[:-1], self.num_kv_heads, self.head_dim)
    k = apply_interleaved_rope(
      self.k_proj(h).view(shape), positions[..., None], self.rope_base,
    )
    v = self.v_proj(h).view(shape)
    return k, v

  def forward(self, x, pos, ctx_kv, attn_mask):
    b, s, _ = x.shape
    nh, nkv = self.num_heads, self.num_kv_heads
    hd      = self.head_dim
    h = self.attn_norm(x)
    q = apply_interleaved_rope(
      self.q_proj(h).view(b, s, nh, hd), pos[..., None], self.rope_base,
    )
    k_blk = apply_interleaved_rope(
      self.k_proj(h).view(b, s, nkv, hd), pos[..., None], self.rope_base,
    )
    v_blk = self.v_proj(h).view(b, s, nkv, hd)
    k_ctx, v_ctx = ctx_kv
    k = torch.cat((k_ctx, k_blk), dim=1).transpose(1, 2)
    v = torch.cat((v_ctx, v_blk), dim=1).transpose(1, 2)
    out = F.scaled_dot_product_attention(
      q.transpose(1, 2), k, v, attn_mask=attn_mask, enable_gqa=nh != nkv,
    )
    x = x + self.attn_out(out.transpose(1, 2).reshape(b, s, nh * hd))
    return x + self.ffn(x)

class LowRankMarkovHead(nn.Module):
  def __init__(self, vocab_size, d_model, markov_rank):
    super().__init__()
    self.in_proj = nn.Linear(d_model, markov_rank, bias=False)
    self.gate    = nn.Linear(d_model, markov_rank, bias=False)
    self.w2      = nn.Linear(markov_rank, vocab_size, bias=False)
    nn.init.normal_(self.w2.weight, std=1e-3)

  def features(self, h, prev_emb):
    return self.gate(h).sigmoid() * self.in_proj(prev_emb)

  def step(self, h_k, prev_emb):
    m_k = self.features(h_k, prev_emb)
    return self.w2(m_k), m_k

class ConfidenceHead(nn.Module):
  def __init__(self, d_model, markov_rank, head_hidden, normal_size):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(d_model + markov_rank, head_hidden),
      nn.GELU(),
      nn.Linear(head_hidden, 1),
    )
    self.register_buffer("temps", torch.ones(normal_size))

  def logits(self, h, m):
    return self.net(torch.cat((h, m), dim=-1)).squeeze(-1).float()

  def forward(self, h, m, calibrated):
    z = self.logits(h, m)
    if calibrated:
      z = z / self.temps[:z.size(1)].to(z.device)
    return z.sigmoid()

class VerifyHead(nn.Module):
  def __init__(self, d_model, head_hidden):
    super().__init__()
    self.h_proj = nn.Linear(d_model, head_hidden, bias=False)
    self.e_proj = nn.Linear(d_model, head_hidden, bias=False)
    self.net = nn.Sequential(
      nn.Linear(head_hidden * 2 + 1, head_hidden),
      nn.GELU(),
      nn.Linear(head_hidden, 1),
    )

  def logits(self, h, tok_emb, dot_logit):
    feat = torch.cat(
      (self.h_proj(h), self.e_proj(tok_emb), dot_logit.to(h.dtype)), dim=-1,
    )
    return self.net(feat).squeeze(-1).float()

  def forward(self, h, tok_emb, dot_logit):
    return self.logits(h, tok_emb, dot_logit).sigmoid()
