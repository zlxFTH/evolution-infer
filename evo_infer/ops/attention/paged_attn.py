from dataclasses import dataclass
from itertools import pairwise
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from ..cuda_ext import load_cuda
from .kv_store import store_kvcache

LOG2E           = 1.0 / math.log(2.0)
WORKSPACE_BYTES = 128 * 1024 * 1024
_WORKSPACES = {}
_WRAPPERS = {}
_EMPTY_MASK = {}

def _local_merge_ext():
  src = Path(__file__).resolve().parents[3] / "csrc" / "local_attn_merge.cu"
  return load_cuda("evo_infer_local_attn_merge", src)

@dataclass(slots=True)
class PagedContext:
  q_offsets   : list[int]
  kv_lens     : list[int]
  block_tables: list[list[int]]
  q_offsets_t : torch.Tensor
  plan        : object = None

def _wrapper(device, kind):
  key = (device, kind)
  if key not in _WRAPPERS:
    import flashinfer

    ws = _WORKSPACES.get(device)
    if ws is None:
      ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
      _WORKSPACES[device] = ws
    if kind == "decode":
      w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "NHD", use_tensor_cores=True,
      )
    elif kind in ("paged", "paged_nocausal"):
      w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
    else:
      w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    _WRAPPERS[key] = w
  return _WRAPPERS[key]

def _paged_meta(ctx, block_size, device):
  indptr, indices, last_len = [0], [], []
  for table, kv_len in zip(ctx.block_tables, ctx.kv_lens):
    pages = (kv_len + block_size - 1) // block_size
    indices.extend(table[:pages])
    indptr.append(len(indices))
    last_len.append((kv_len - 1) % block_size + 1)
  return (
    torch.tensor(indptr, dtype=torch.int32, device=device),
    torch.tensor(indices, dtype=torch.int32, device=device),
    torch.tensor(last_len, dtype=torch.int32, device=device),
  )

def _plan(q, k_cache, ctx):
  if ctx.attn_plan is not None:
    return ctx.attn_plan
  h_q, d = q.shape[1], q.shape[2]
  block_size, h_kv = k_cache.shape[1], k_cache.shape[2]
  device, q_dtype, kv_dtype = q.device, q.dtype, k_cache.dtype
  if ctx.is_prefill and ctx.q_lens == ctx.kv_lens:
    w = _wrapper(device, "ragged")
    w.plan(
      ctx.q_offsets_t, ctx.q_offsets_t, h_q, h_kv, d,
      causal=True, q_data_type=q_dtype, kv_data_type=kv_dtype,
    )
    ctx.attn_plan = ("ragged", w)
  elif ctx.max_q_len == 1:
    indptr, indices, last_len = _paged_meta(ctx, block_size, device)
    w = _wrapper(device, "decode")
    w.plan(
      indptr, indices, last_len, h_q, h_kv, d, block_size,
      q_data_type=q_dtype, kv_data_type=kv_dtype,
    )
    ctx.attn_plan = ("paged", w)
  else:
    indptr, indices, last_len = _paged_meta(ctx, block_size, device)
    w = _wrapper(device, "paged")
    w.plan(
      ctx.q_offsets_t, indptr, indices, last_len, h_q, h_kv, d, block_size,
      causal=True, q_data_type=q_dtype, kv_data_type=kv_dtype,
    )
    ctx.attn_plan = ("paged", w)
  return ctx.attn_plan

def _flashinfer_attention(q, k, v, k_cache, v_cache, ctx):
  kind, wrapper = _plan(q, k_cache, ctx)
  if kind == "ragged":
    return wrapper.run(q, k, v)
  return wrapper.run(q, (k_cache, v_cache))

def _cpu_paged_attention(q, k_cache, v_cache, ctx):
  out = torch.empty_like(q)
  block_size = k_cache.shape[1]
  for i, (start, end) in enumerate(pairwise(ctx.q_offsets)):
    q_len, kv_len = end - start, ctx.kv_lens[i]
    pages = (kv_len + block_size - 1) // block_size
    ids = torch.tensor(
      ctx.block_tables[i][:pages], dtype=torch.long, device=k_cache.device,
    )
    k_i = k_cache.index_select(0, ids).flatten(0, 1)[:kv_len]
    v_i = v_cache.index_select(0, ids).flatten(0, 1)[:kv_len]
    mask = causal_lower_right(q_len, kv_len) if q_len > 1 else None
    qi, ki, vi = (
      t.transpose(0, 1).unsqueeze(0) for t in (q[start:end], k_i, v_i)
    )
    o = F.scaled_dot_product_attention(
      qi, ki, vi, attn_mask=mask, enable_gqa=True,
    )
    out[start:end] = o.squeeze(0).transpose(0, 1)
  return out

def paged_attention(q, k, v, k_cache, v_cache, ctx):
  store_kvcache(k, v, k_cache, v_cache, ctx.kv_slots)
  if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
    return _flashinfer_attention(q, k, v, k_cache, v_cache, ctx)
  return _cpu_paged_attention(q, k_cache, v_cache, ctx)

def _local_block_attn(q, k_blk, v_blk, q_offsets, intra_mask):
  total, h_q, d = q.shape
  h_kv          = k_blk.size(1)
  repeat        = h_q // h_kv
  scale         = d ** -0.5
  q_lens        = [e - s for s, e in pairwise(q_offsets)]

  if len(set(q_lens)) == 1:
    b, s = len(q_lens), q_lens[0]
    qf   = q.view(b, s, h_q, d).float().transpose(1, 2)
    kf   = k_blk.view(b, s, h_kv, d).float().transpose(1, 2)
    vf   = v_blk.view(b, s, h_kv, d).float().transpose(1, 2)
    if repeat > 1:
      kf = kf.repeat_interleave(repeat, dim=1)
      vf = vf.repeat_interleave(repeat, dim=1)
    sc = (qf @ kf.transpose(-1, -2)) * scale
    if intra_mask == "causal":
      tri = torch.ones((s, s), dtype=torch.bool, device=q.device).triu(1)
      sc  = sc.masked_fill(tri, -torch.inf)
    elif intra_mask is not None:
      sc = sc.masked_fill(~intra_mask, -torch.inf)
    lse = (torch.logsumexp(sc, dim=-1) * LOG2E).transpose(1, 2)
    out = (sc.softmax(dim=-1) @ vf).transpose(1, 2)
    return (
      out.reshape(total, h_q, d).to(q.dtype).contiguous(),
      lse.reshape(total, h_q).contiguous(),
    )

  o_out   = torch.empty_like(q)
  lse_out = torch.empty((total, h_q), dtype=torch.float32, device=q.device)
  for s, e in pairwise(q_offsets):
    n  = e - s
    qf = q[s : e].float().transpose(0, 1)
    kf = k_blk[s : e].float().transpose(0, 1)
    vf = v_blk[s : e].float().transpose(0, 1)
    if repeat > 1:
      kf = kf.repeat_interleave(repeat, dim=0)
      vf = vf.repeat_interleave(repeat, dim=0)
    sc = (qf @ kf.transpose(-1, -2)) * scale
    if intra_mask == "causal":
      tri = torch.ones((n, n), dtype=torch.bool, device=q.device).triu(1)
      sc  = sc.masked_fill(tri, -torch.inf)
    elif intra_mask is not None:
      sc = sc.masked_fill(~intra_mask, -torch.inf)
    lse_out[s : e] = (torch.logsumexp(sc, dim=-1) * LOG2E).transpose(0, 1)
    o_out[s : e]   = (sc.softmax(dim=-1) @ vf).transpose(0, 1).to(q.dtype)
  return o_out, lse_out

def _cpu_paged_cross_attention(
  q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
):
  out        = torch.empty_like(q)
  block_size = k_cache.size(1)
  dev        = q.device
  for i, (s, e) in enumerate(pairwise(paged_ctx.q_offsets)):
    q_len, kv_len = e - s, paged_ctx.kv_lens[i]
    if kv_len > 0:
      pages = (kv_len + block_size - 1) // block_size
      ids   = torch.tensor(
        paged_ctx.block_tables[i][: pages], dtype=torch.long, device=dev,
      )
      k_ctx = k_cache.index_select(0, ids).flatten(0, 1)[: kv_len]
      v_ctx = v_cache.index_select(0, ids).flatten(0, 1)[: kv_len]
      k_i   = torch.cat((k_ctx, k_blk[s : e]), dim=0)
      v_i   = torch.cat((v_ctx, v_blk[s : e]), dim=0)
    else:
      k_i, v_i = k_blk[s : e], v_blk[s : e]
    mask = None
    if intra_mask == "causal":
      intra = torch.ones((q_len, q_len), dtype=torch.bool, device=dev).tril()
      if kv_len > 0:
        ctx_ok = torch.ones((q_len, kv_len), dtype=torch.bool, device=dev)
        mask   = torch.cat((ctx_ok, intra), dim=1)
      else:
        mask = intra
    elif intra_mask is not None:
      if kv_len > 0:
        ctx_ok = torch.ones((q_len, kv_len), dtype=torch.bool, device=dev)
        mask   = torch.cat((ctx_ok, intra_mask), dim=1)
      else:
        mask = intra_mask
    qi, ki, vi = (t.transpose(0, 1).unsqueeze(0) for t in (q[s : e], k_i, v_i))
    o = F.scaled_dot_product_attention(
      qi, ki, vi, attn_mask=mask, enable_gqa=True,
    )
    out[s : e] = o.squeeze(0).transpose(0, 1)
  return out

def paged_cross_attention(
  q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
):
  if (
    q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
    and all(l > 0 for l in paged_ctx.kv_lens)
  ):
    import flashinfer

    if paged_ctx.plan is None:
      h_q, d         = q.size(1), q.size(2)
      block_size     = k_cache.size(1)
      h_kv           = k_cache.size(2)
      indptr, idx, last = _paged_meta(paged_ctx, block_size, q.device)
      w = _wrapper(q.device, "paged_nocausal")
      w.plan(
        paged_ctx.q_offsets_t, indptr, idx, last, h_q, h_kv, d, block_size,
        causal=False, q_data_type=q.dtype, kv_data_type=k_cache.dtype,
      )
      paged_ctx.plan = w
    o_ctx, lse_ctx = paged_ctx.plan.run(
      q, (k_cache, v_cache), return_lse=True,
    )
    q_lens = [e - s for s, e in pairwise(paged_ctx.q_offsets)]
    if (
      q.dtype == torch.bfloat16 and q.size(2) in (64, 128, 256)
      and len(set(q_lens)) == 1
    ):
      if intra_mask is None:
        mode = 0
        mask = _EMPTY_MASK.get(q.device)
        if mask is None:
          mask = torch.empty(0, dtype=torch.bool, device=q.device)
          _EMPTY_MASK[q.device] = mask
      elif intra_mask == "causal":
        mode = 1
        mask = _EMPTY_MASK.get(q.device)
        if mask is None:
          mask = torch.empty(0, dtype=torch.bool, device=q.device)
          _EMPTY_MASK[q.device] = mask
      else:
        mode = 2
        mask = intra_mask.contiguous()
      return _local_merge_ext().local_attn_merge(
        q.contiguous(), k_blk.contiguous(), v_blk.contiguous(),
        o_ctx.contiguous(), lse_ctx.contiguous(), mask,
        len(q_lens), q_lens[0], mode,
      )
    o_blk, lse_blk = _local_block_attn(
      q, k_blk, v_blk, paged_ctx.q_offsets, intra_mask,
    )
    return flashinfer.merge_state(o_ctx, lse_ctx, o_blk, lse_blk)[0]
  return _cpu_paged_cross_attention(
    q, k_blk, v_blk, k_cache, v_cache, paged_ctx, intra_mask,
  )
