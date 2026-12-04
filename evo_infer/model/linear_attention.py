from collections import defaultdict
from itertools import pairwise

import torch
from torch import nn
import torch.nn.functional as F

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.cache import Cache
from ..params import Model
from .gdn import chunk_gated_delta
from .norm import RMSNormGated

class LinearAttention(nn.Module):
  def __init__(self, layer_id: int, cfg: Model | None = None):
    super().__init__()

    self.layer_id = layer_id
    self.cfg = cfg or Model()
    self.chunked_gdn = False

    self.in_proj_qkv = nn.Linear(
      self.cfg.hidden_size, self.cfg.conv_dim, bias=False,
    )
    self.in_proj_a = nn.Linear(
      self.cfg.hidden_size, self.cfg.linear_num_v_heads, bias=False,
    )
    self.in_proj_b = nn.Linear(
      self.cfg.hidden_size, self.cfg.linear_num_v_heads, bias=False,
    )
    self.in_proj_z = nn.Linear(
      self.cfg.hidden_size, self.cfg.v_dim, bias=False,
    )

    self.conv1d = nn.Conv1d(
      in_channels=self.cfg.conv_dim,
      out_channels=self.cfg.conv_dim,
      kernel_size=self.cfg.linear_num_kernel,
      groups=self.cfg.conv_dim,
      padding=self.cfg.linear_num_kernel - 1,
      bias=False,
    )

    self.dt_bias = nn.Parameter(torch.ones(self.cfg.linear_num_v_heads))
    self.A_log = nn.Parameter(torch.zeros(self.cfg.linear_num_v_heads))
    self.norm = RMSNormGated(
      self.cfg.linear_head_dim, self.cfg.rms_norm_eps,
    )
    self.out_proj = nn.Linear(
      self.cfg.v_dim, self.cfg.hidden_size, bias=False,
    )

  def forward(
    self, x: torch.Tensor, cache: Cache | PagedCache | None,
    *, tree_parents: list[int] | None = None,
    tree_conv_idx: torch.Tensor | None = None,
    batch_ctx: BatchContext | None = None,
  ):
    seq_len = x.shape[0]

    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x).view(
      seq_len, self.cfg.linear_num_v_heads, self.cfg.linear_head_dim,
    )
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)

    qkv_t = qkv.transpose(0, 1)
    if batch_ctx is not None:
      qkv = self._batch_conv(qkv_t, cache, batch_ctx)
    elif tree_parents is not None:
      conv_state = (
        qkv_t.new_zeros(self.cfg.conv_shape)
        if cache is None else cache.conv_state[self.layer_id]
      )
      all_qkv = torch.cat([conv_state, qkv_t], dim=1)
      w = self.conv1d.weight.squeeze(1)[:, None, :]
      # Match Conv1d: accumulate in FP32 and cast back before SiLU.
      if all_qkv.dtype in (torch.float16, torch.bfloat16):
        all_qkv, w = all_qkv.float(), w.float()
      windows = all_qkv[:, tree_conv_idx]
      qkv = F.silu((windows * w).sum(dim=-1).to(qkv_t.dtype)).transpose(0, 1)
    elif cache is None or cache.is_prefill:
      if cache is not None:
        cache.upd_conv_cache(self.layer_id, qkv_t)
      qkv = F.silu(self.conv1d(qkv_t)[:, : seq_len]).transpose(0, 1)
    else:
      window = torch.cat([cache.conv_state[self.layer_id], qkv_t], dim=1)
      cache.upd_conv_cache(self.layer_id, qkv_t)
      qkv = F.silu(
        F.conv1d(window, self.conv1d.weight, groups=self.cfg.conv_dim),
      ).transpose(0, 1)

    q, k, v = torch.split(
      qkv, [self.cfg.qk_dim, self.cfg.qk_dim, self.cfg.v_dim], dim=-1,
    )
    q = q.reshape(seq_len, self.cfg.linear_num_kq_heads, -1)
    k = k.reshape(seq_len, self.cfg.linear_num_kq_heads, -1)
    v = v.reshape(seq_len, self.cfg.linear_num_v_heads, -1)

    # 原地复制，不是拼接
    q = q.repeat_interleave(3, dim=1)
    k = k.repeat_interleave(3, dim=1)

    # 下面全部用 float32
    q = (
      F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
      * (self.cfg.linear_head_dim ** -0.5)
    )
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    # Match Qwen3_5GatedDeltaNet: apply sigmoid before casting to FP32.
    beta = b.sigmoid().float()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    if batch_ctx is not None:
      out = torch.empty_like(v)
      states = cache.recur_state[self.layer_id]
      for i, (start, end) in enumerate(pairwise(batch_ctx.cu_seqlens_q)):
        span = slice(start, end)
        gdn_id = batch_ctx.gdn_ids[i]
        out[span], state = self._recur(
          q[span], k[span], v[span], g[span], beta[span], states[gdn_id],
        )
        states[gdn_id].copy_(state)
    else:
      state = (
        torch.zeros(
          self.cfg.recur_shape, dtype=torch.float32, device=x.device,
        )
        if cache is None else cache.recur_state[self.layer_id]
      )
      out, state = self._recur(q, k, v, g, beta, state, tree_parents)
      if cache is not None and tree_parents is None:
        cache.upd_recur_cache(self.layer_id, state)

    out = out.to(x.dtype)
    out = self.norm(
      out.reshape(-1, self.cfg.linear_head_dim),
      z.reshape(-1, self.cfg.linear_head_dim),
    )
    return self.out_proj(out.reshape(seq_len, -1))

  def _batch_conv(self, qkv, cache: PagedCache, ctx: BatchContext):
    out = torch.empty_like(qkv)
    states = cache.conv_state[self.layer_id]
    width = states.size(-1)
    for i, (start, end) in enumerate(pairwise(ctx.cu_seqlens_q)):
      q_len = end - start
      qkv_i = qkv[:, start:end]
      state = states[ctx.gdn_ids[i]]
      if ctx.context_lens[i] == q_len:
        out[:, start:end] = self.conv1d(qkv_i)[:, :q_len]
        window = F.pad(qkv_i, (width - q_len, 0)) if q_len < width else qkv_i
      else:
        window = torch.cat((state, qkv_i), dim=1)
        out[:, start:end] = F.conv1d(
          window, self.conv1d.weight, groups=self.cfg.conv_dim,
        )
      state.copy_(window[:, window.size(-1) - width:])
    return F.silu(out).transpose(0, 1)

  def _recur(self, q, k, v, g, beta, state, tree_parents=None):
    if tree_parents is None and self.chunked_gdn and len(q) >= 8:
      return chunk_gated_delta(q, k, v, g, beta, state)
    out = torch.zeros_like(v)

    def step(t, st):
      kt = k[t][:, :, None]
      st = st * g[t].exp()[:, None, None]
      kv_mem = (st * kt).sum(dim=1)
      delta = (v[t] - kv_mem) * beta[t][:, None]
      st = st + kt * delta[:, None, :]
      out[t] = (st * q[t][:, :, None]).sum(dim=1)
      return st

    if tree_parents is None:
      for t in range(len(q)):
        state = step(t, state)
    else:
      rem_children = defaultdict(int)
      for p in tree_parents:
        rem_children[p] += 1
      states = {-1: state.clone()}
      for t, p in enumerate(tree_parents):
        rem_children[p] -= 1
        st = states[p].clone() if rem_children[p] > 0 else states.pop(p)
        st = step(t, st)
        if rem_children[t] > 0:
          states[t] = st
    return out, state
