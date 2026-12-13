from pathlib import Path

import torch
import torch.nn.functional as F

from .cuda_ext import load_cuda

def _ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "elementwise.cu"
  return load_cuda("evo_infer_elementwise", src)

def _can_bf16_vec(x):
  return (
    not torch.is_grad_enabled()
    and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    and x.size(-1) % 8 == 0
  )

def rms_norm(x, weight, eps):
  if _can_bf16_vec(x) and weight.dtype == torch.bfloat16:
    return _ext().rms_norm(x, weight, eps)
  xx = x.float()
  rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + eps)
  return (xx * rms * (1.0 + weight.float())).to(x.dtype)

def fused_add_rms_norm(x, residual, weight, eps):
  if (
    _can_bf16_vec(x) and residual.is_contiguous()
    and residual.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
  ):
    return _ext().fused_add_rms_norm(x, residual, weight, eps)
  res = residual + x
  return rms_norm(res, weight, eps), res

def rms_norm_gated(x, gate, weight, eps):
  if (
    x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    and gate.is_contiguous() and gate.dtype == torch.bfloat16
    and weight.dtype == torch.bfloat16 and x.size(-1) == 128
  ):
    return _ext().rms_norm_gated(x, gate, weight, eps)
  xx = x.float()
  rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + eps)
  out = (xx * rms).to(x.dtype) * weight
  return (out * F.silu(gate.float())).to(x.dtype)
