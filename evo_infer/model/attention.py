from itertools import pairwise

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.cache import Cache
from ..cache.kv_store import store_kvcache
from ..params import Model
from .norm import RMSNorm
from .rope import RoPE

def _sdpa(q, k, v, mask, is_causal=False):
  q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
  out = F.scaled_dot_product_attention(
    q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=True,
  )
  return out.squeeze(0).transpose(0, 1)

class Attention(nn.Module):
  def __init__(self, layer_id: int, cfg: Model | None = None):
    super().__init__()

    self.layer_id = layer_id
    self.cfg = cfg or Model()

    self.q_proj = nn.Linear(
      self.cfg.hidden_size, self.cfg.num_heads * self.cfg.head_dim * 2,
      bias=False,
    )
    self.k_proj = nn.Linear(
      self.cfg.hidden_size, self.cfg.num_kv_heads * self.cfg.head_dim,
      bias=False,
    )
    self.v_proj = nn.Linear(
      self.cfg.hidden_size, self.cfg.num_kv_heads * self.cfg.head_dim,
      bias=False,
    )
    self.o_proj = nn.Linear(
      self.cfg.num_heads * self.cfg.head_dim, self.cfg.hidden_size,
      bias=False,
    )

    self.q_norm = RMSNorm(self.cfg.head_dim, self.cfg.rms_norm_eps)
    self.k_norm = RMSNorm(self.cfg.head_dim, self.cfg.rms_norm_eps)
    self.rope = RoPE(self.cfg)

  def forward(
    self, positions: torch.Tensor, x: torch.Tensor,
    cache: Cache | PagedCache | None, *, tree_mask: torch.Tensor | None = None,
    batch_ctx: BatchContext | None = None,
  ):
    seq_len = x.shape[0]

    q, gate = torch.chunk(
      self.q_proj(x).view(
        seq_len, self.cfg.num_heads, self.cfg.head_dim * 2,
      ), 2, dim=-1,
    )
    gate = gate.reshape(seq_len, -1)
    k = self.k_proj(x).view(
      seq_len, self.cfg.num_kv_heads, self.cfg.head_dim,
    )
    v = self.v_proj(x).view(
      seq_len, self.cfg.num_kv_heads, self.cfg.head_dim,
    )

    q = self.q_norm(q)
    k = self.k_norm(k)
    q, k = self.rope(positions, q, k)

    if batch_ctx is not None:
      out = self._paged_attention(q, k, v, cache, batch_ctx)
    else:
      if cache is not None:
        if tree_mask is not None:
          k, v = cache.upd_kv_cache(self.layer_id, k, v, temporary=True)
        else:
          cache.upd_kv_cache(self.layer_id, k, v)
          end = cache.seq_len + seq_len
          k, v = (
            cache.k_cache[self.layer_id][:end],
            cache.v_cache[self.layer_id][:end],
          )
      mask = tree_mask
      is_causal = tree_mask is None and (cache is None or cache.is_prefill)
      if mask is None and not is_causal and seq_len > 1:
        mask = causal_lower_right(seq_len, k.size(0))
      out = _sdpa(q, k, v, mask, is_causal)
    return self.o_proj(out.reshape(seq_len, -1) * torch.sigmoid(gate))

  def _paged_attention(self, q, k, v, cache: PagedCache, ctx: BatchContext):
    layer = self.layer_id
    store_kvcache(
      k, v, cache.k_cache[layer], cache.v_cache[layer], ctx.slot_mapping,
    )
    out = torch.empty_like(q)
    for i, (start, end) in enumerate(pairwise(ctx.cu_seqlens_q)):
      q_len, ctx_len = end - start, ctx.context_lens[i]
      k_i, v_i = cache.gather_kv(layer, ctx.block_tables[i], ctx_len)
      mask = causal_lower_right(q_len, ctx_len) if q_len > 1 else None
      out[start:end] = _sdpa(q[start:end], k_i, v_i, mask)
    return out
