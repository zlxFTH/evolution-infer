from functools import cache

import torch

@cache
def _store_kernel(cache_shape, k_dtype, v_dtype):
  try:
    import tilelang
    import tilelang.language as T
  except ImportError:
    return None

  @tilelang.jit(target="cuda")
  def kernel():
    n = T.dynamic("n")
    _, heads, dim = cache_shape
    shape = (n, heads, dim)

    @T.prim_func
    def scatter(
      k: T.Tensor(shape, k_dtype), v: T.Tensor(shape, v_dtype),
      k_cache: T.Tensor(cache_shape, k_dtype),
      v_cache: T.Tensor(cache_shape, v_dtype), slots: T.Tensor((n,), "int64"),
    ):
      # One block per token, with a warp-aligned tile over its KV elements.
      with T.Kernel(n, threads=128) as i:
        slot = slots[i]
        if slot >= 0:
          for h, d in T.Parallel(heads, dim):
            k_cache[slot, h, d] = k[i, h, d]
            v_cache[slot, h, d] = v[i, h, d]

    return scatter

  return kernel()

def store_kvcache(key, value, k_cache, v_cache, slot_mapping):
  k_flat, v_flat = k_cache.flatten(0, 1), v_cache.flatten(0, 1)
  if key.is_cuda and key.size(0):
    kernel = _store_kernel(
      tuple(k_flat.shape), str(k_flat.dtype).split(".")[-1],
      str(v_flat.dtype).split(".")[-1],
    )
    if kernel is not None:
      kernel(
        key.to(k_flat.dtype).contiguous(), value.to(v_flat.dtype).contiguous(),
        k_flat, v_flat, slot_mapping.contiguous(),
      )
      return

  valid = slot_mapping >= 0
  slots = slot_mapping[valid]
  k_flat[slots] = key[valid].to(k_flat.dtype)
  v_flat[slots] = value[valid].to(v_flat.dtype)
