import torch
import torch.nn.functional as F
from torch import nn

from ..model.mlp import GatedMLP
from ..model.norm import RMS_NORM_EPS, RMSNorm, RMSNormGated
from ..ops.gdn import gated_delta_recur
from ..ops.rope import ROPE_BASE, apply_interleaved_rope

class CachedAttnBlock(nn.Module):
  def __init__(self, d, n_heads):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.virt_norm = RMSNorm(d, RMS_NORM_EPS)
    self.virt_q = nn.Linear(d, d, bias=False)
    self.virt_k = nn.Linear(d, d, bias=False)
    self.virt_v = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)

  def forward(self, virt, positions, x_win, q_win, k_win, v_win, mask):
    b, m, w, d = x_win.shape
    h, hd = self.n_heads, self.head_dim
    vn = self.virt_norm(virt)
    v_pos = (positions - 1)[:, :, None]
    vq = apply_interleaved_rope(
      self.virt_q(vn).view(b, m, h, hd), v_pos, ROPE_BASE,
    )[:, :, :, None, :]
    vk = apply_interleaved_rope(
      self.virt_k(vn).view(b, m, h, hd), v_pos, ROPE_BASE,
    )[:, :, :, None, :]
    vv = self.virt_v(vn).view(b, m, h, 1, hd)
    q = torch.cat((vq, q_win), dim=3).reshape(b * m, h, w + 1, hd)
    k = torch.cat((vk, k_win), dim=3).reshape(b * m, h, w + 1, hd)
    v = torch.cat((vv, v_win), dim=3).reshape(b * m, h, w + 1, hd)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    states = torch.cat((virt[:, :, None, :], x_win), dim=2)
    states = states + self.o_proj(out.transpose(1, 2).reshape(b, m, w + 1, d))
    return states + self.ffn(states)

class SelfAttnBlock(nn.Module):
  def __init__(self, d, n_heads):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.norm = RMSNorm(d, RMS_NORM_EPS)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.k_proj = nn.Linear(d, d, bias=False)
    self.v_proj = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)

  def forward(self, states, mask):
    b, m, seq, d = states.shape
    h, hd = self.n_heads, self.head_dim
    s = self.norm(states)
    pos = torch.arange(seq, device=states.device)[None, None, :, None]
    q = apply_interleaved_rope(
      self.q_proj(s).view(b, m, seq, h, hd), pos, ROPE_BASE,
    )
    k = apply_interleaved_rope(
      self.k_proj(s).view(b, m, seq, h, hd), pos, ROPE_BASE,
    )
    v = self.v_proj(s).view(b, m, seq, h, hd)
    q = q.permute(0, 1, 3, 2, 4).reshape(b * m, h, seq, hd)
    k = k.permute(0, 1, 3, 2, 4).reshape(b * m, h, seq, hd)
    v = v.permute(0, 1, 3, 2, 4).reshape(b * m, h, seq, hd)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    states = states + self.o_proj(out.transpose(1, 2).reshape(b, m, seq, d))
    return states + self.ffn(states)

class GDNBlock(nn.Module):
  N_HEADS = 8
  CONV_KERNEL = 4

  def __init__(self, d, n_heads):
    super().__init__()
    self.d = d
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.norm = RMSNorm(d, RMS_NORM_EPS)
    self.in_proj_qkv = nn.Linear(d, 3 * d, bias=False)
    self.in_proj_a = nn.Linear(d, n_heads, bias=False)
    self.in_proj_b = nn.Linear(d, n_heads, bias=False)
    self.in_proj_z = nn.Linear(d, d, bias=False)
    self.conv1d = nn.Conv1d(
      in_channels=3 * d, out_channels=3 * d,
      kernel_size=self.CONV_KERNEL, groups=3 * d,
      padding=self.CONV_KERNEL - 1, bias=False,
    )
    self.dt_bias = nn.Parameter(torch.ones(n_heads))
    self.A_log = nn.Parameter(torch.zeros(n_heads))
    self.norm_gated = RMSNormGated(self.head_dim, RMS_NORM_EPS)
    self.out_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)

  def forward_seq(self, states, conv_state, recur_state, chunked):
    s, d = states.shape
    h, hd = self.n_heads, self.head_dim
    x = self.norm(states)
    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x).view(s, h, hd)
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)
    width = self.CONV_KERNEL - 1
    qkv_t = qkv.transpose(0, 1)
    if conv_state is None:
      conv_state = qkv_t.new_zeros((qkv_t.size(0), width))
    window = torch.cat((conv_state, qkv_t), dim=1)
    qkv = F.silu(F.conv1d(window, self.conv1d.weight, groups=window.size(0)))
    new_conv = window[:, window.size(1) - width:]
    q, k, v = torch.split(qkv.transpose(0, 1), [d, d, d], dim=-1)
    q = q.reshape(s, h, hd)
    k = k.reshape(s, h, hd)
    v = v.reshape(s, h, hd)
    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (hd ** -0.5)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    beta = b.sigmoid().float()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if recur_state is None:
      recur_state = states.new_zeros((h, hd, hd), dtype=torch.float32)
    out, new_recur = gated_delta_recur(q, k, v, g, beta, recur_state, chunked)
    out = out.to(states.dtype)
    out = self.norm_gated(out.reshape(-1, hd), z.reshape(-1, hd))
    states = states + self.out_proj(out.reshape(s, -1))
    return states + self.ffn(states), new_conv, new_recur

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
      z = z / self.temps.to(z.device)
    return z.sigmoid()
