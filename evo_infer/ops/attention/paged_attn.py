from itertools import pairwise

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .kv_store import store_kvcache

WORKSPACE_BYTES = 128 * 1024 * 1024
_WORKSPACES = {}
_WRAPPERS = {}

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
    elif kind == "paged":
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
