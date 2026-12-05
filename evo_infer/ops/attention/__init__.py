from . import flash_attn, my_attn, pytorch
from .kv_store import store_kvcache

BACKENDS = {
  'pytorch'   : pytorch.paged_attention,
  'flash_attn': flash_attn.paged_attention,
  'my_attn'   : my_attn.paged_attention,
}

def paged_attention(q, k, v, k_cache, v_cache, ctx, backend):
  store_kvcache(k, v, k_cache, v_cache, ctx.slot_mapping)
  assert backend in BACKENDS
  return BACKENDS[backend](q, k, v, k_cache, v_cache, ctx)
