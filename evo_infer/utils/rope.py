from functools import cache
from pathlib import Path

from ..ops.cuda_ext import load_cuda

@cache
def _irope_ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "interleaved_rope.cu"
  return load_cuda("evo_infer_interleaved_rope", src)

def apply_interleaved_rope(x, positions, base):
  return _irope_ext().interleaved_rope(
    x.contiguous(), positions.contiguous(), float(base),
  )

def split_qkv_interleaved_rope(qkv, positions, h_q, h_kv, base):
  return _irope_ext().split_qkv_interleaved_rope(
    qkv.contiguous(), positions.contiguous(), h_q, h_kv, float(base),
  )
