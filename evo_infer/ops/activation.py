from functools import cache
from pathlib import Path

from .cuda_ext import load_cuda

@cache
def _ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "elementwise.cu"
  return load_cuda("evo_infer_elementwise", src)

def silu_and_mul(gate, up):
  return _ext().silu_and_mul(gate, up)

def mul_sigmoid(x, gate):
  return _ext().mul_sigmoid(x, gate)
