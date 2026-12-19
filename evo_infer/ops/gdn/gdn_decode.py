from functools import cache
from pathlib import Path

from ..cuda_ext import load_cuda

FUSED_GDN_MAX_Q = 16

@cache
def _ext():
  src = Path(__file__).resolve().parents[3] / "csrc" / "gdn_decode.cu"
  return load_cuda("evo_infer_gdn_decode", src)

def can_use_fused_gdn_decode(gdn):
  return gdn.max_len <= FUSED_GDN_MAX_Q

def fused_gdn_decode(
  qkv, z, a, b, A_log, dt_bias, norm_weight, states, gdn, h_kq, h_v, eps,
  write_out=True,
):
  empty = qkv.new_empty((0, 0)) if not write_out else None
  z_t = z if write_out else empty
  nw_t = norm_weight if write_out else empty
  return _ext().fused_gdn_decode(
    qkv, z_t, a, b, A_log, dt_bias, nw_t, states,
    gdn.offsets, gdn.ids, gdn.out_ids, h_kq, h_v, eps, gdn.max_len, write_out,
  )
