import torch

WORKSPACE_BYTES = 128 * 1024 * 1024
_WORKSPACES = {}
_WRAPPERS = {}

def _workspace(device):
  ws = _WORKSPACES.get(device)
  if ws is None:
    ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    _WORKSPACES[device] = ws
  return ws

def flashinfer_wrapper(device, kind):
  key = (device, kind)
  if key not in _WRAPPERS:
    import flashinfer

    ws = _workspace(device)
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

def make_decode_graph_wrapper(device, indptr_buf, indices_buf, last_buf):
  import flashinfer

  return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
    _workspace(device), "NHD", use_cuda_graph=True,
    paged_kv_indptr_buffer=indptr_buf,
    paged_kv_indices_buffer=indices_buf,
    paged_kv_last_page_len_buffer=last_buf,
    use_tensor_cores=True,
  )

def paged_meta(block_tables, ctx_lens, block_size):
  indptr, indices, last_len = [0], [], []
  for table, ctx_len in zip(block_tables, ctx_lens):
    pages = (ctx_len + block_size - 1) // block_size
    indices.extend(table[:pages])
    indptr.append(len(indices))
    last_len.append((ctx_len - 1) % block_size + 1)
  return (
    torch.tensor(indptr, dtype=torch.int32),
    torch.tensor(indices, dtype=torch.int32),
    torch.tensor(last_len, dtype=torch.int32),
  )

def plan_attention(
  seq_offsets, ctx_lens, block_tables, max_seq_len, is_prefill, params,
):
  device       = params.runtime.device
  dtype        = params.runtime.dtype
  block_size   = params.cache.block_size
  m            = params.model
  h_q, h_kv, d = m.num_heads, m.num_kv_heads, m.head_dim
  if is_prefill:
    w = flashinfer_wrapper(device, "ragged")
    w.plan(
      seq_offsets, seq_offsets, h_q, h_kv, d,
      causal=True, q_data_type=dtype, kv_data_type=dtype,
    )
    return "ragged", w

  indptr, indices, last_len = paged_meta(block_tables, ctx_lens, block_size)
  if max_seq_len == 1:
    w = flashinfer_wrapper(device, "decode")
    w.plan(
      indptr, indices, last_len, h_q, h_kv, d, block_size,
      q_data_type=dtype, kv_data_type=dtype,
    )
  else:
    w = flashinfer_wrapper(device, "paged")
    w.plan(
      seq_offsets, indptr, indices, last_len, h_q, h_kv, d, block_size,
      causal=True, q_data_type=dtype, kv_data_type=dtype,
    )
  return "paged", w

def paged_attention(q, k, v, k_cache, v_cache, ctx):
  kind, wrapper = ctx.attn_plan
  if kind == "ragged":
    return wrapper.run(q, k, v)
  return wrapper.run(q, (k_cache, v_cache))
