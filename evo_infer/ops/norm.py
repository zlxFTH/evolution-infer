from functools import cache
from pathlib import Path

from .cuda_ext import load_cuda

@cache
def _ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "elementwise.cu"
  return load_cuda("evo_infer_elementwise", src)

def rms_norm(x, weight, eps):
  return _ext().rms_norm(x, weight, eps)

def fused_add_rms_norm(x, residual, weight, eps):
  return _ext().fused_add_rms_norm(x, residual, weight, eps)

def rms_norm_gated(x, gate, weight, eps):
  return _ext().rms_norm_gated(x, gate, weight, eps)
