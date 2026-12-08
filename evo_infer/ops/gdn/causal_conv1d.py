from itertools import pairwise
from pathlib import Path

import torch
import torch.nn.functional as F

from ..cuda_ext import load_cuda

def _ext():
  src = Path(__file__).resolve().parents[3] / "csrc" / "causal_conv1d.cu"
  return load_cuda("evo_infer_causal_conv1d", src)

def _cpu_causal_conv1d(qkv, weight, states, ctx):
  out = torch.empty_like(qkv)
  w0, w1, w2, w3 = (w.float() for w in weight)
  for i, (start, end) in enumerate(pairwise(ctx.q_offsets)):
    slot = ctx.gdn_ids[i]
    if slot < 0 or start >= end:
      continue
    state = states[slot]
    s0, s1, s2 = state[0].float(), state[1].float(), state[2].float()
    r0, r1, r2 = state[0].clone(), state[1].clone(), state[2].clone()
    for t in range(start, end):
      rx = qkv[t]
      x = rx.float()
      acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3
      out[t] = F.silu(acc).to(qkv.dtype)
      s0, s1, s2 = s1, s2, x
      r0, r1, r2 = r1, r2, rx
    state[0], state[1], state[2] = r0, r1, r2
  return out

def batch_causal_conv1d(qkv, weight, states, ctx):
  if qkv.is_cuda:
    return _ext().causal_conv1d(
      qkv, weight, states, ctx.q_offsets_t, ctx.gdn_ids_t, ctx.max_q_len,
    )
  return _cpu_causal_conv1d(qkv, weight, states, ctx)
