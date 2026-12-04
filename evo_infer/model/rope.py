import torch
from torch import nn

from ..params import Model

def rotate_half(x: torch.Tensor):
  x1 = x[..., : x.shape[-1] // 2]
  x2 = x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)

class RoPE(nn.Module):
  def __init__(self, cfg: Model | None = None):
    super().__init__()

    self.cfg = cfg or Model()
    inv_freq = 1.0 / (self.cfg.base ** (
      torch.arange(0, self.cfg.rotary_dim, 2, dtype=torch.float32)
      / self.cfg.rotary_dim
    ))
    t = torch.arange(self.cfg.max_positions, dtype=torch.float32)
    freq = torch.outer(t, inv_freq)
    emb = torch.cat((freq, freq), dim=-1)

    # persistent=False 不存进权重文件
    self.register_buffer("cos_cached", emb.cos(), persistent=False)
    self.register_buffer("sin_cached", emb.sin(), persistent=False)

  # positions: [seq_len]
  # q: [seq_len, num_heads, head_dim]
  # k: [seq_len, num_kv_heads, head_dim]
  def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
    cos = self.cos_cached[positions].unsqueeze(1).to(q.dtype)
    sin = self.sin_cached[positions].unsqueeze(1).to(q.dtype)

    q_rot, q_pass = (
      q[..., : self.cfg.rotary_dim], q[..., self.cfg.rotary_dim :]
    )
    k_rot, k_pass = (
      k[..., : self.cfg.rotary_dim], k[..., self.cfg.rotary_dim :]
    )

    q_rot = q_rot * cos + rotate_half(q_rot) * sin
    k_rot = k_rot * cos + rotate_half(k_rot) * sin

    return (
      torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1),
    )
