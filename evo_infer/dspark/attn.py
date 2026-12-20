from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path

import torch

from ..ops.attention.paged_attn import flashinfer_wrapper, paged_meta
from ..ops.cuda_ext import load_cuda

_EMPTY_MASK = {}

def empty_mask(device):
  mask = _EMPTY_MASK.get(device)
  if mask is None:
    mask = torch.empty(0, dtype=torch.bool, device=device)
    _EMPTY_MASK[device] = mask
  return mask

def _contig(t):
  return t if t.is_contiguous() else t.contiguous()

@cache
def _local_merge_ext():
  src = Path(__file__).resolve().parents[2] / "csrc" / "local_attn_merge.cu"
  return load_cuda("evo_infer_local_attn_merge", src)

@dataclass(slots=True)
class PagedContext:
  q_offsets   : list[int]
  kv_lens     : list[int]
  block_tables: list[list[int]]
  q_offsets_t : torch.Tensor
  plan        : object = None

def paged_cross_attention(
  q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
):
  if paged_ctx.plan is None:
    h_q, d            = q.size(1), q.size(2)
    block_size        = k_cache.size(1)
    h_kv              = k_cache.size(2)
    indptr, idx, last = paged_meta(
      paged_ctx.block_tables, paged_ctx.kv_lens, block_size,
    )
    q_offsets_cpu = torch.tensor(paged_ctx.q_offsets, dtype=torch.int32)
    w = flashinfer_wrapper(q.device, "paged_nocausal")
    w.plan(
      q_offsets_cpu, indptr, idx, last, h_q, h_kv, d, block_size,
      causal=False, q_data_type=q.dtype, kv_data_type=k_cache.dtype,
    )
    paged_ctx.plan = w

  o_ctx, lse_ctx = paged_ctx.plan.run(q, (k_cache, v_cache), return_lse=True)
  if isinstance(intra_mask, list):
    ext = _local_merge_ext()
    outs = [
      ext.local_attn_merge(
        _contig(q[s:e]), _contig(k_blk[s:e]), _contig(v_blk[s:e]),
        _contig(o_ctx[s:e]), _contig(lse_ctx[s:e]), _contig(m),
        1, e - s, 2,
      )
      for (s, e), m in zip(pairwise(paged_ctx.q_offsets), intra_mask)
    ]
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
  q_lens = [e - s for s, e in pairwise(paged_ctx.q_offsets)]
  if intra_mask in (None, "causal"):
    mode = 0 if intra_mask is None else 1
    mask = empty_mask(q.device)
  else:
    mode = 2
    mask = _contig(intra_mask)
  return _local_merge_ext().local_attn_merge(
    _contig(q), _contig(k_blk), _contig(v_blk),
    _contig(o_ctx), _contig(lse_ctx), mask,
    len(q_lens), q_lens[0], mode,
  )
