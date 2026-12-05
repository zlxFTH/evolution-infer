from itertools import pairwise

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

def attention(q, k, v, mask=None, is_causal=False):
  q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
  out = F.scaled_dot_product_attention(
    q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=True,
  )
  return out.squeeze(0).transpose(0, 1)

def paged_attention(q, k, v, k_cache, v_cache, ctx):
  out = torch.empty_like(q)
  for i, (start, end) in enumerate(pairwise(ctx.cu_seqlens_q)):
    q_len, ctx_len = end - start, ctx.context_lens[i]
    block_size = k_cache.shape[1]
    pages = (ctx_len + block_size - 1) // block_size
    ids = torch.tensor(
      ctx.block_tables[i][:pages], dtype=torch.long, device=k_cache.device,
    )
    k_i = k_cache.index_select(0, ids).flatten(0, 1)[:ctx_len]
    v_i = v_cache.index_select(0, ids).flatten(0, 1)[:ctx_len]
    mask = causal_lower_right(q_len, ctx_len) if q_len > 1 else None
    out[start:end] = attention(q[start:end], k_i, v_i, mask)
  return out
