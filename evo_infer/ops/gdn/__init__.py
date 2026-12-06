from . import my_gdn, pytorch
from .pytorch import gated_delta_recur

BACKENDS = {'pytorch': pytorch, 'my_gdn': my_gdn}

def batch_causal_conv1d(qkv, weight, states, ctx, backend):
  assert backend in BACKENDS
  return BACKENDS[backend].batch_causal_conv1d(qkv, weight, states, ctx)

def batch_gated_delta(q, k, v, g, beta, states, ctx, backend, chunked=False):
  assert backend in BACKENDS
  return BACKENDS[backend].batch_gated_delta(
    q, k, v, g, beta, states, ctx, chunked=chunked,
  )
