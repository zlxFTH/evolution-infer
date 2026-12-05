from itertools import accumulate

import torch

def _block_table(block_tables, device):
  width = max(len(row) for row in block_tables)
  rows = [list(row) + [-1] * (width - len(row)) for row in block_tables]
  return torch.tensor(rows, dtype=torch.int32, device=device)

def paged_attention(q, k, v, k_cache, v_cache, ctx):
  from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

  max_q = max(ctx.seqlens_q)
  max_k = max(ctx.context_lens)

  if ctx.is_prefill and ctx.seqlens_q == ctx.context_lens:
    cu_q = torch.tensor(
      ctx.cu_seqlens_q, dtype=torch.int32, device=q.device,
    )
    return flash_attn_varlen_func(
      q, k, v, cu_q, cu_q, max_q, max_q, causal=True,
    )

  if not ctx.is_prefill and max_q == 1:
    seqlens = torch.tensor(
      ctx.context_lens, dtype=torch.int32, device=q.device,
    )
    table = _block_table(ctx.block_tables, q.device)
    return flash_attn_with_kvcache(
      q.unsqueeze(1), k_cache, v_cache, cache_seqlens=seqlens,
      block_table=table, causal=True,
    ).squeeze(1)

  cu_q = torch.tensor(ctx.cu_seqlens_q, dtype=torch.int32, device=q.device)
  cu_k = torch.tensor(
    list(accumulate(ctx.context_lens, initial=0)),
    dtype=torch.int32, device=q.device,
  )
  table = _block_table(ctx.block_tables, q.device)
  return flash_attn_varlen_func(
    q, k_cache, v_cache, cu_q, cu_k, max_q, max_k, causal=True,
    block_table=table,
  )
