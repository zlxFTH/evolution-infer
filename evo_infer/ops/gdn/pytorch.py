from itertools import pairwise

import torch
import torch.nn.functional as F

CHUNK_SIZE = 64

def chunk_gated_delta(q, k, v, g, beta, state, chunk_size):
  """Gated delta 递推，块内用三角求解，
  块间传递 recurrent state。"""
  length = len(q)
  width = min(chunk_size, length)
  pad = (-length) % width
  q, k, v = (
    F.pad(x.transpose(0, 1), (0, 0, 0, pad)).unflatten(1, (-1, width))
    for x in (q, k, v)
  )
  g, beta = (
    F.pad(x.T, (0, pad)).unflatten(1, (-1, width))
    for x in (g, beta)
  )

  cumulative = g.cumsum(-1)
  future = torch.ones(width, width, dtype=torch.bool, device=q.device).triu(1)
  decay = (cumulative[..., None] - cumulative.unsqueeze(-2)).masked_fill(
    future, -torch.inf,
  ).exp()
  from_start = cumulative.exp()[..., None]
  beta_k = k * beta[..., None]
  system = (beta_k @ k.transpose(-1, -2)) * decay
  updates = torch.linalg.solve_triangular(
    system, v * beta[..., None], upper=False, unitriangular=True,
  )
  state_keys = torch.linalg.solve_triangular(
    system, beta_k * from_start, upper=False, unitriangular=True,
  )
  within = (q @ k.transpose(-1, -2)) * decay
  q = q * from_start
  carry = from_start[:, :, -1:, :]
  k = k * (cumulative[..., -1:] - cumulative).exp()[..., None]

  outputs = []
  for i in range(q.shape[1]):
    delta = updates[:, i] - state_keys[:, i] @ state
    outputs.append(q[:, i] @ state + within[:, i] @ delta)
    state = carry[:, i] * state + k[:, i].transpose(-1, -2) @ delta
  return torch.cat(outputs, dim=1).transpose(0, 1)[:length], state

def gated_delta_recur(q, k, v, g, beta, state, chunked):
  if chunked and len(q) >= 8:
    return chunk_gated_delta(q, k, v, g, beta, state, CHUNK_SIZE)
  out = torch.zeros_like(v)

  def step(t, st):
    kt = k[t][:, :, None]
    st = st * g[t].exp()[:, None, None]
    kv_mem = (st * kt).sum(dim=1)
    delta = (v[t] - kv_mem) * beta[t][:, None]
    st = st + kt * delta[:, None, :]
    out[t] = (st * q[t][:, :, None]).sum(dim=1)
    return st

  for t in range(len(q)):
    state = step(t, state)
  return out, state

def batch_gated_delta(q, k, v, g, beta, states, ctx, chunked):
  out = torch.empty_like(v)
  for i, (start, end) in enumerate(pairwise(ctx.q_offsets)):
    span = slice(start, end)
    gdn_id = ctx.gdn_ids[i]
    out[span], state = gated_delta_recur(
      q[span], k[span], v[span], g[span], beta[span], states[gdn_id], chunked,
    )
    states[gdn_id].copy_(state)
  return out

def batch_causal_conv1d(qkv, weight, states, ctx):
  out = torch.empty_like(qkv)
  width = states.size(-1)
  groups = weight.shape[0]
  for i, (start, end) in enumerate(pairwise(ctx.q_offsets)):
    q_len = end - start
    qkv_i = qkv[:, start:end]
    state = states[ctx.gdn_ids[i]]
    if ctx.kv_lens[i] == q_len:
      out[:, start:end] = F.conv1d(
        qkv_i, weight, padding=width, groups=groups,
      )[:, :q_len]
      window = F.pad(qkv_i, (width - q_len, 0)) if q_len < width else qkv_i
    else:
      window = torch.cat((state, qkv_i), dim=1)
      out[:, start:end] = F.conv1d(window, weight, groups=groups)
    state.copy_(window[:, window.size(-1) - width:])
  return F.silu(out).transpose(0, 1)
