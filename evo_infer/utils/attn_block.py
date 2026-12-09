import torch
import torch.nn.functional as F
from torch import nn

from ..model.mlp import GatedMLP
from ..model.norm import RMS_NORM_EPS, RMSNorm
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
