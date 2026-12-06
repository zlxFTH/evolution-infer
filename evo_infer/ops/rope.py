import torch

def rotate_half(x):
  x1 = x[..., : x.shape[-1] // 2]
  x2 = x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)

def apply_rope(q, k, cos, sin):
  rotary_dim = cos.shape[-1]
  cos = cos.unsqueeze(1).to(q.dtype)
  sin = sin.unsqueeze(1).to(q.dtype)

  q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
  k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

  q_rot = q_rot * cos + rotate_half(q_rot) * sin
  k_rot = k_rot * cos + rotate_half(k_rot) * sin

  return (
    torch.cat((q_rot, q_pass), dim=-1),
    torch.cat((k_rot, k_pass), dim=-1),
  )
