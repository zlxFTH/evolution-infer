from pathlib import Path

import torch

from .cuda_ext import load_cuda

ROPE_BASE = 1000.0

def _ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "qk_norm_rope.cu"
  return load_cuda("evo_infer_qk_norm_rope", src)

def _irope_ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "interleaved_rope.cu"
  return load_cuda("evo_infer_interleaved_rope", src)

def can_use_fused_qk_norm_rope(q_gate, cos_cache):
  return (
    q_gate.is_cuda and q_gate.dtype == torch.bfloat16
    and q_gate.is_contiguous() and q_gate.size(2) == 512
    and cos_cache.size(1) == 64
  )

def fused_qk_norm_rope(
  q_gate, k, positions, cos_cache, sin_cache, q_norm_w, k_norm_w, eps,
):
  return _ext().fused_qk_norm_rope(
    q_gate, k, positions, cos_cache, sin_cache, q_norm_w, k_norm_w, eps,
  )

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

def apply_interleaved_rope(x, positions, base):
  if (
    x.is_cuda and x.dtype == torch.bfloat16 and not torch.is_grad_enabled()
    and x.ndim == 3 and x.size(0) > 0 and x.size(2) % 2 == 0
  ):
    pos = (
      positions.squeeze(1)
      if positions.ndim == 2 and positions.size(1) == 1 else positions
    )
    if pos.ndim == 1 and pos.size(0) == x.size(0):
      return _irope_ext().interleaved_rope(
        x.contiguous(), pos.to(torch.int64).contiguous(), float(base),
      )
  half = x.size(-1) // 2
  freq = torch.arange(half, device=x.device, dtype=torch.float32) / half
  ang = positions.to(torch.float32)[..., None] / (base ** freq)
  cos, sin = ang.cos(), ang.sin()
  x0, x1 = x[..., 0::2].float(), x[..., 1::2].float()
  out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
  return out.flatten(-2).to(x.dtype)

def split_qkv_interleaved_rope(qkv, positions, h_q, h_kv, base):
  if (
    qkv.is_cuda and qkv.dtype == torch.bfloat16 and not torch.is_grad_enabled()
    and qkv.ndim == 3 and qkv.size(0) > 0 and qkv.size(2) % 2 == 0
  ):
    return _irope_ext().split_qkv_interleaved_rope(
      qkv.contiguous(), positions.to(torch.int64).contiguous(),
      h_q, h_kv, float(base),
    )
  q, k, v = qkv.split((h_q, h_kv, h_kv), dim=1)
  pos     = positions[:, None]
  return (
    apply_interleaved_rope(q, pos, base),
    apply_interleaved_rope(k, pos, base),
    v,
  )
