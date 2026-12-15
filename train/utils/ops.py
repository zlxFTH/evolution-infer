import torch
import torch.nn.functional as F
from torch import nn

CHUNK_SIZE = 64
CONV_WIDTH = 3
QK_L2_EPS  = 1e-6
ROPE_BASE  = 1000.0

def rms_norm(x, weight, eps):
  xx  = x.float()
  rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + eps)
  return (xx * rms * (1.0 + weight.float())).to(x.dtype)

def fused_add_rms_norm(x, residual, weight, eps):
  res = residual + x
  return rms_norm(res, weight, eps), res

def rms_norm_gated(x, gate, weight, eps):
  xx  = x.float()
  rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + eps)
  out = (xx * rms).to(x.dtype) * weight
  return (out * F.silu(gate.float())).to(x.dtype)

class RMSNorm(nn.Module):
  def __init__(self, dim, eps):
    super().__init__()
    self.eps    = eps
    self.weight = nn.Parameter(torch.zeros(dim))

  def forward(self, x):
    return rms_norm(x, self.weight, self.eps)

def gated_mlp(mod, x):
  z = rms_norm(x, mod.norm.weight, mod.norm.eps)
  return mod.down(F.silu(mod.gate(z)) * mod.up(z))

def apply_interleaved_rope(x, positions, base):
  half = x.size(-1) // 2
  freq = torch.arange(half, device=x.device, dtype=torch.float32) / half
  ang  = positions.to(torch.float32)[..., None] / (base ** freq)
  cos, sin = ang.cos(), ang.sin()
  x0, x1   = x[..., 0::2].float(), x[..., 1::2].float()
  out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
  return out.flatten(-2).to(x.dtype)

def encode_features(encoder, hidden):
  x = sum(
    proj(rms_norm(h, norm.weight, norm.eps))
    for proj, norm, h in zip(encoder.projs, encoder.norms, hidden)
  )
  return rms_norm(x, encoder.out_norm.weight, encoder.out_norm.eps)

def chunk_gated_delta(q, k, v, g, beta, state, chunk_size):
  length = len(q)
  width  = min(chunk_size, length)
  pad    = (-length) % width
  q, k, v = (
    F.pad(x.transpose(0, 1), (0, 0, 0, pad)).unflatten(1, (-1, width))
    for x in (q, k, v)
  )
  g, beta = (
    F.pad(x.T, (0, pad)).unflatten(1, (-1, width)) for x in (g, beta)
  )

  cumulative = g.cumsum(-1)
  future     = torch.ones(
    width, width, dtype=torch.bool, device=q.device,
  ).triu(1)
  decay      = (cumulative[..., None] - cumulative.unsqueeze(-2)).masked_fill(
    future, -torch.inf,
  ).exp()
  from_start = cumulative.exp()[..., None]
  beta_k     = k * beta[..., None]
  system     = (beta_k @ k.transpose(-1, -2)) * decay
  updates    = torch.linalg.solve_triangular(
    system, v * beta[..., None], upper=False, unitriangular=True,
  )
  state_keys = torch.linalg.solve_triangular(
    system, beta_k * from_start, upper=False, unitriangular=True,
  )
  within = (q @ k.transpose(-1, -2)) * decay
  q      = q * from_start
  carry  = from_start[:, :, -1:, :]
  k      = k * (cumulative[..., -1:] - cumulative).exp()[..., None]

  outputs = []
  for i in range(q.shape[1]):
    delta = updates[:, i] - state_keys[:, i] @ state
    outputs.append(q[:, i] @ state + within[:, i] @ delta)
    state = carry[:, i] * state + k[:, i].transpose(-1, -2) @ delta
  return torch.cat(outputs, dim=1).transpose(0, 1)[:length], state

def gated_delta_recur(q, k, v, g, beta, state):
  if len(q) >= 8:
    with torch.amp.autocast(q.device.type, enabled=False):
      return chunk_gated_delta(q, k, v, g, beta, state, CHUNK_SIZE)
  out = torch.zeros_like(v)
  for t in range(len(q)):
    kt     = k[t][:, :, None]
    state  = state * g[t].exp()[:, None, None]
    kv_mem = (state * kt).sum(dim=1)
    delta  = (v[t] - kv_mem) * beta[t][:, None]
    state  = state + kt * delta[:, None, :]
    out[t] = (state * q[t][:, :, None]).sum(dim=1)
  return out, state

def gdn_forward_seq(gdn, x):
  s, d   = x.shape
  nh, hd = gdn.num_heads, gdn.head_dim
  h      = rms_norm(x, gdn.norm.weight, gdn.norm.eps)
  qkv    = gdn.in_proj_qkv(h)
  z      = gdn.in_proj_z(h)
  a      = gdn.in_proj_a(h)
  b      = gdn.in_proj_b(h)

  qkv_t  = qkv.transpose(0, 1)
  window = torch.cat((qkv_t.new_zeros((3 * d, CONV_WIDTH)), qkv_t), dim=1)
  qkv    = F.silu(F.conv1d(window, gdn.conv1d.weight, groups=3 * d))

  q, k, v = qkv.transpose(0, 1).reshape(s, 3, nh, hd).unbind(1)
  q       = F.normalize(q.float(), p=2, dim=-1, eps=QK_L2_EPS) * (hd ** -0.5)
  k       = F.normalize(k.float(), p=2, dim=-1, eps=QK_L2_EPS)
  beta    = b.sigmoid().float()
  g       = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)

  recur  = z.new_zeros((nh, hd, hd), dtype=torch.float32)
  out, _ = gated_delta_recur(q, k, v.float(), g, beta, recur)
  out    = rms_norm_gated(
    out.to(z.dtype).reshape(-1, hd), z.reshape(-1, hd),
    gdn.norm_gated.weight, gdn.norm_gated.eps,
  ).reshape(s, d)

  z_ffn, x = fused_add_rms_norm(
    gdn.out_proj(out), x, gdn.ffn.norm.weight, gdn.ffn.norm.eps,
  )
  return x + gdn.ffn.down(F.silu(gdn.ffn.gate(z_ffn)) * gdn.ffn.up(z_ffn))
