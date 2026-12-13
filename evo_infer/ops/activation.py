from pathlib import Path

import torch
import torch.nn.functional as F

from .cuda_ext import load_cuda

def _ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "elementwise.cu"
  return load_cuda("evo_infer_elementwise", src)

def _can_bf16_vec(a, b):
  return (
    not torch.is_grad_enabled()
    and a.is_cuda and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    and a.is_contiguous() and b.is_contiguous() and a.numel() % 8 == 0
  )

def silu_and_mul(gate, up):
  if _can_bf16_vec(gate, up):
    return _ext().silu_and_mul(gate, up)
  return F.silu(gate) * up

def mul_sigmoid(x, gate):
  if _can_bf16_vec(x, gate):
    return _ext().mul_sigmoid(x, gate)
  return x * torch.sigmoid(gate)
