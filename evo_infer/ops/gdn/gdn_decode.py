from pathlib import Path

import torch

from ..cuda_ext import load_cuda

FUSED_GDN_HEAD_DIM = 128
FUSED_GDN_MAX_Q = 16

def _ext():
  src = Path(__file__).resolve().parents[3] / "csrc" / "gdn_decode.cu"
  return load_cuda("evo_infer_gdn_decode", src)

def can_use_fused_gdn_decode(qkv, head_dim, batch):
  return (
    qkv.is_cuda and qkv.dtype == torch.bfloat16
    and head_dim == FUSED_GDN_HEAD_DIM and batch.max_q_len <= FUSED_GDN_MAX_Q
  )

def fused_gdn_decode(
  qkv, z, a, b, A_log, dt_bias, norm_weight, states, batch, h_kq, h_v, eps,
):
  return _ext().fused_gdn_decode(
    qkv, z, a, b, A_log, dt_bias, norm_weight, states,
    batch.q_offsets_t, batch.gdn_ids_t, h_kq, h_v, eps, batch.max_q_len,
  )
