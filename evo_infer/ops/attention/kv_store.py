from functools import cache
import os

import tilelang
import tilelang.language as T

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

@cache
def _store_kernel(cache_shape, k_dtype, v_dtype):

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

def store_kvcache(key, value, k_cache, v_cache, kv_slots):
  if not key.size(0):
    return
  k_flat, v_flat = k_cache.flatten(0, 1), v_cache.flatten(0, 1)
  kernel = _store_kernel(
    tuple(k_flat.shape), str(k_flat.dtype).split(".")[-1],
    str(v_flat.dtype).split(".")[-1],
  )
  kernel(
    key.to(k_flat.dtype).contiguous(), value.to(v_flat.dtype).contiguous(),
    k_flat, v_flat, kv_slots.contiguous(),
  )
