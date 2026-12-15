from pathlib import Path

from ..cuda_ext import load_cuda

def _ext():
  src = Path(__file__).resolve().parents[3] / "csrc" / "conv.cu"
  return load_cuda("evo_infer_conv", src)

def conv(qkv, weight, states, gdn):
  return _ext().conv(qkv, weight, states, gdn.offsets, gdn.ids, gdn.max_len)
