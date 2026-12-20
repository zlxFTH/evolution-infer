from functools import cache
from pathlib import Path

from .cuda_ext import load_cuda

@cache
def _ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "qk_norm_rope.cu"
  return load_cuda("evo_infer_qk_norm_rope", src)

def fused_qk_norm_rope(
  qkv, positions, kv_slots, cos_cache, sin_cache, q_norm_w, k_norm_w,
  k_cache, v_cache, h_q, h_kv, eps, return_kv,
):
  return _ext().fused_qk_norm_rope(
    qkv, positions, kv_slots, cos_cache, sin_cache, q_norm_w, k_norm_w,
    k_cache, v_cache, h_q, h_kv, eps, return_kv,
  )
