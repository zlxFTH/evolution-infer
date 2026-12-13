from functools import cache
from itertools import pairwise
import os

import torch
import torch.nn.functional as F

from ..norm import rms_norm_gated

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

CHUNK_SIZE = 64
HEAD_DIM = 128

def _get_chunk_meta(ctx, device):
  if ctx.gdn_chunks is not None:
    return ctx.gdn_chunks
  starts, lens, seq_off = [], [], [0]
  for i in range(len(ctx.q_lens)):
    s, e = ctx.q_offsets[i], ctx.q_offsets[i + 1]
    for pos in range(s, e, CHUNK_SIZE):
      starts.append(pos)
      lens.append(min(CHUNK_SIZE, e - pos))
    seq_off.append(len(starts))
  meta = (
    len(starts),
    torch.tensor(starts, dtype=torch.int32, device=device),
    torch.tensor(lens, dtype=torch.int32, device=device),
    torch.tensor(seq_off, dtype=torch.int32, device=device),
  )
  ctx.gdn_chunks = meta
  return meta

@cache
def _wy_prep_kernel(h_kq, h_v):
  import tilelang
  import tilelang.language as T

  C = CHUNK_SIZE
  D = HEAD_DIM
  repeat = h_v // h_kq
  qk_dim = h_kq * D
  v_dim = h_v * D
  conv_dim = 2 * qk_dim + v_dim
  q_scale = D ** -0.5

  @tilelang.jit(target="cuda")
  def factory():
    num_tok = T.dynamic("num_tok")
    num_chk = T.dynamic("num_chk")

    @T.prim_func
    def wy_prep(
      qkv: T.Tensor((num_tok, conv_dim), "bfloat16"),
      a: T.Tensor((num_tok, h_v), "bfloat16"),
      b: T.Tensor((num_tok, h_v), "bfloat16"),
      A_log: T.Tensor((h_v,), "bfloat16"),
      dt_bias: T.Tensor((h_v,), "bfloat16"),
      chk_starts: T.Tensor((num_chk,), "int32"),
      chk_lens: T.Tensor((num_chk,), "int32"),
      q_out: T.Tensor((num_chk, h_kq, C, D), "bfloat16"),
      k_out: T.Tensor((num_chk, h_kq, C, D), "bfloat16"),
      w_out: T.Tensor((num_chk, h_v, C, D), "bfloat16"),
      u_out: T.Tensor((num_chk, h_v, C, D), "bfloat16"),
      g_out: T.Tensor((num_chk, h_v, C), "float32"),
    ):
      with T.Kernel(num_chk, h_v, threads=128) as (cid, hv):
        hk = hv // repeat
        t0 = chk_starts[cid]
        clen = chk_lens[cid]

        buf0 = T.alloc_shared((C, D), "bfloat16")
        buf1 = T.alloc_shared((C, D), "bfloat16")
        a_mat = T.alloc_shared((C, C), "float32")
        inv16 = T.alloc_shared((4, 16, 16), "float32")
        m_s = T.alloc_shared((C, C), "bfloat16")
        off_s = T.alloc_shared((C, C), "bfloat16")
        g_s = T.alloc_shared((C,), "float32")
        g_tmp = T.alloc_shared((C,), "float32")
        beta_s = T.alloc_shared((C,), "float32")

        tmp_f = T.alloc_fragment((C, D), "float32")
        sq_f = T.alloc_fragment((C, D), "float32")
        norm_f = T.alloc_fragment((C,), "float32")
        a_frag = T.alloc_fragment((C, C), "float32")
        t_frag = T.alloc_fragment((C, C), "float32")
        out_f = T.alloc_fragment((C, D), "float32")

        neg_exp_A = -T.exp(T.Cast("float32", A_log[hv]))
        dt_b = T.Cast("float32", dt_bias[hv])

        for i in T.Parallel(C):
          if i < clen:
            av = T.Cast("float32", a[t0 + i, hv]) + dt_b
            sp = T.if_then_else(av > 20.0, av, T.log(1.0 + T.exp(av)))
            g_s[i] = neg_exp_A * sp
            bv = T.Cast("float32", b[t0 + i, hv])
            sig = T.Cast("bfloat16", 1.0 / (1.0 + T.exp(-bv)))
            beta_s[i] = T.Cast("float32", sig)
          else:
            g_s[i] = 0.0
            beta_s[i] = 0.0

        # 6-step Hillis-Steele parallel prefix sum (64 elements)
        for s in T.unroll(6):
          stride = 1 << s
          for i in T.Parallel(C):
            g_tmp[i] = T.if_then_else(
              i >= stride, g_s[i] + g_s[i - stride], g_s[i],
            )
          for i in T.Parallel(C):
            g_s[i] = g_tmp[i]

        for i in T.Parallel(C):
          g_out[cid, hv, i] = g_s[i]

        # 1. Q L2-norm (only head 0 of each GQA group writes q_out)
        if hv % repeat == 0:
          for i, d in T.Parallel(C, D):
            if i < clen:
              tmp_f[i, d] = T.Cast("float32", qkv[t0 + i, hk * D + d])
            else:
              tmp_f[i, d] = 0.0
            sq_f[i, d] = tmp_f[i, d] * tmp_f[i, d]
          T.reduce_sum(sq_f, norm_f, dim=1)
          for i, d in T.Parallel(C, D):
            inv_q = T.rsqrt(T.max(norm_f[i], 1e-12)) * q_scale
            buf0[i, d] = T.Cast("bfloat16", tmp_f[i, d] * inv_q)
          T.copy(buf0, q_out[cid, hk, :, :])

        # 2. K L2-norm -> buf1 = K_norm, buf0 = K_norm * beta
        for i, d in T.Parallel(C, D):
          if i < clen:
            tmp_f[i, d] = T.Cast("float32", qkv[t0 + i, qk_dim + hk * D + d])
          else:
            tmp_f[i, d] = 0.0
          sq_f[i, d] = tmp_f[i, d] * tmp_f[i, d]
        T.reduce_sum(sq_f, norm_f, dim=1)
        for i, d in T.Parallel(C, D):
          inv_k = T.rsqrt(T.max(norm_f[i], 1e-12))
          kn = tmp_f[i, d] * inv_k
          tmp_f[i, d] = kn
          buf1[i, d] = T.Cast("bfloat16", kn)
          buf0[i, d] = T.Cast("bfloat16", kn * beta_s[i])

        if hv % repeat == 0:
          T.copy(buf1, k_out[cid, hk, :, :])

        # 3. A = strict_lower((K * beta) @ K^T * exp(g_i - g_j))
        T.gemm(buf0, buf1, a_frag, transpose_B=True, clear_accum=True)
        for i, j in T.Parallel(C, C):
          if i > j:
            a_mat[i, j] = a_frag[i, j] * T.exp(g_s[i] - g_s[j])
          else:
            a_mat[i, j] = 0.0

        # 4. Hierarchical 16 -> 32 -> 64 Tensor-Core inversion of (I + A):
        # 4a. Invert four 16x16 diagonal blocks in parallel (only 15 steps)
        for blk, r, c in T.Parallel(4, 16, 16):
          inv16[blk, r, c] = T.if_then_else(r == c, 1.0, 0.0)

        for r in T.serial(1, 16):
          for blk, c in T.Parallel(4, 16):
            if c < r:
              rr = blk * 16 + r
              cc = blk * 16 + c
              acc = T.alloc_var("float32")
              acc = -a_mat[rr, cc]
              for m in T.serial(c + 1, r):
                acc = acc - a_mat[rr, blk * 16 + m] * inv16[blk, m, c]
              inv16[blk, r, c] = acc

        # Pack m_s (block-diag 16x16 inv) and off_s (-A_10 & -A_32)
        for i, j in T.Parallel(C, C):
          bi = i // 16
          bj = j // 16
          if bi == bj:
            m_s[i, j] = T.Cast("bfloat16", inv16[bi, i % 16, j % 16])
            off_s[i, j] = T.Cast("bfloat16", 0.0)
          elif (bi == 1 and bj == 0) or (bi == 3 and bj == 2):
            m_s[i, j] = T.Cast("bfloat16", 0.0)
            off_s[i, j] = T.Cast("bfloat16", -a_mat[i, j])
          else:
            m_s[i, j] = T.Cast("bfloat16", 0.0)
            off_s[i, j] = T.Cast("bfloat16", 0.0)

        # 4b. Merge 16 -> 32: M_off16 = (-M_diag @ A_off16) @ M_diag
        T.gemm(m_s, off_s, t_frag, clear_accum=True)
        for i, j in T.Parallel(C, C):
          off_s[i, j] = T.Cast("bfloat16", t_frag[i, j])
        T.gemm(off_s, m_s, t_frag, clear_accum=True)

        # Now m_s = 32x32 block-diag inverse, off_s = -A_bot_left
        for i, j in T.Parallel(C, C):
          bi = i // 16
          bj = j // 16
          upd = T.Or(T.And(bi == 1, bj == 0), T.And(bi == 3, bj == 2))
          m_s[i, j] = T.if_then_else(
            upd, T.Cast("bfloat16", t_frag[i, j]), m_s[i, j],
          )
          off_s[i, j] = T.if_then_else(
            T.And(i >= 32, j < 32),
            T.Cast("bfloat16", -a_mat[i, j]),
            T.Cast("bfloat16", 0.0),
          )

        # 4c. Merge 32 -> 64: M_bot_left = (-M_32 @ A_bot_left) @ M_32
        T.gemm(m_s, off_s, t_frag, clear_accum=True)
        for i, j in T.Parallel(C, C):
          off_s[i, j] = T.Cast("bfloat16", t_frag[i, j])
        T.gemm(off_s, m_s, t_frag, clear_accum=True)
        for i, j in T.Parallel(C, C):
          m_s[i, j] = T.if_then_else(
            T.And(i >= 32, j < 32),
            T.Cast("bfloat16", t_frag[i, j]),
            m_s[i, j],
          )

        # 5. Reuse buf0 = K_norm * beta * exp(g), buf1 = V * beta
        for i, d in T.Parallel(C, D):
          buf0[i, d] = T.Cast(
            "bfloat16", tmp_f[i, d] * beta_s[i] * T.exp(g_s[i]),
          )
          if i < clen:
            vv = T.Cast("float32", qkv[t0 + i, 2 * qk_dim + hv * D + d])
            buf1[i, d] = T.Cast("bfloat16", vv * beta_s[i])
          else:
            buf1[i, d] = T.Cast("bfloat16", 0.0)

        # W = A_inv @ buf0, U = A_inv @ buf1
        T.gemm(m_s, buf0, out_f, clear_accum=True)
        T.copy(out_f, w_out[cid, hv, :, :])
        T.gemm(m_s, buf1, out_f, clear_accum=True)
        T.copy(out_f, u_out[cid, hv, :, :])

    return wy_prep

  return factory()

@cache
def _fused_h_o_kernel(h_kq, h_v, bv):
  import tilelang
  import tilelang.language as T

  C = CHUNK_SIZE
  D = HEAD_DIM
  num_v = D // bv
  threads = 256 if bv == 128 else 128
  repeat = h_v // h_kq

  @tilelang.jit(target="cuda")
  def factory():
    num_tok = T.dynamic("num_tok")
    num_chk = T.dynamic("num_chk")
    num_seq = T.dynamic("num_seq")
    max_s = T.dynamic("max_s")

    @T.prim_func
    def fused_h_o(
      q_in: T.Tensor((num_chk, h_kq, C, D), "bfloat16"),
      k_in: T.Tensor((num_chk, h_kq, C, D), "bfloat16"),
      w_in: T.Tensor((num_chk, h_v, C, D), "bfloat16"),
      u_in: T.Tensor((num_chk, h_v, C, D), "bfloat16"),
      g_in: T.Tensor((num_chk, h_v, C), "float32"),
      chk_starts: T.Tensor((num_chk,), "int32"),
      chk_lens: T.Tensor((num_chk,), "int32"),
      seq_chk_off: T.Tensor((num_seq + 1,), "int32"),
      gdn_ids: T.Tensor((num_seq,), "int32"),
      recur_state: T.Tensor((max_s, h_v, D, D), "float32"),
      out: T.Tensor((num_tok, h_v, D), "bfloat16"),
    ):
      with T.Kernel(h_v, num_seq, num_v, threads=threads) as (hv, b, iv):
        slot = gdn_ids[b]
        if slot >= 0:
          hk = hv // repeat
          v0 = iv * bv
          c0 = seq_chk_off[b]
          c1 = seq_chk_off[b + 1]

          h_frag = T.alloc_fragment((D, bv), "float32")
          h_s = T.alloc_shared((D, bv), "bfloat16")
          buf_a = T.alloc_shared((C, D), "bfloat16")
          buf_b = T.alloc_shared((C, D), "bfloat16")
          delta_s = T.alloc_shared((C, bv), "bfloat16")
          within_s = T.alloc_shared((C, C), "bfloat16")
          g_s = T.alloc_shared((C,), "float32")

          wh_frag = T.alloc_fragment((C, bv), "float32")
          within_frag = T.alloc_fragment((C, C), "float32")
          o_frag = T.alloc_fragment((C, bv), "float32")

          T.copy(recur_state[slot, hv, :, v0 : v0 + bv], h_frag)

          for cid in T.serial(c0, c1):
            t0 = chk_starts[cid]
            clen = chk_lens[cid]

            T.copy(w_in[cid, hv, :, :], buf_a)
            T.copy(u_in[cid, hv, :, v0 : v0 + bv], delta_s)
            T.copy(g_in[cid, hv, :], g_s)
            for k, j in T.Parallel(D, bv):
              h_s[k, j] = T.Cast("bfloat16", h_frag[k, j])

            T.gemm(buf_a, h_s, wh_frag, clear_accum=True)
            for i, j in T.Parallel(C, bv):
              delta_s[i, j] = T.Cast(
                "bfloat16", T.Cast("float32", delta_s[i, j]) - wh_frag[i, j],
              )

            T.copy(q_in[cid, hk, :, :], buf_a)
            T.copy(k_in[cid, hk, :, :], buf_b)
            T.gemm(
              buf_a, buf_b, within_frag, transpose_B=True, clear_accum=True,
            )
            for i, j in T.Parallel(C, C):
              if i >= j:
                within_s[i, j] = T.Cast(
                  "bfloat16", within_frag[i, j] * T.exp(g_s[i] - g_s[j]),
                )
              else:
                within_s[i, j] = T.Cast("bfloat16", 0.0)

            g_last = g_s[clen - 1]
            for i, d in T.Parallel(C, D):
              buf_a[i, d] = T.Cast(
                "bfloat16", T.Cast("float32", buf_a[i, d]) * T.exp(g_s[i]),
              )
              if i < clen:
                buf_b[i, d] = T.Cast(
                  "bfloat16",
                  T.Cast("float32", buf_b[i, d]) * T.exp(g_last - g_s[i]),
                )
              else:
                buf_b[i, d] = T.Cast("bfloat16", 0.0)

            T.gemm(buf_a, h_s, o_frag, clear_accum=True)
            T.gemm(within_s, delta_s, o_frag, clear_accum=False)
            for i, j in T.Parallel(C, bv):
              if i < clen:
                out[t0 + i, hv, v0 + j] = T.Cast("bfloat16", o_frag[i, j])

            carry = T.exp(g_last)
            for k, j in T.Parallel(D, bv):
              h_frag[k, j] = h_frag[k, j] * carry
            T.gemm(buf_b, delta_s, h_frag, transpose_A=True, clear_accum=False)

          T.copy(h_frag, recur_state[slot, hv, :, v0 : v0 + bv])

    return fused_h_o

  return factory()

def chunk_gated_delta(q, k, v, g, beta, state, chunk_size):
  """PyTorch 可微版 Gated Delta 递推（训练与 CPU 兜底用）。"""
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

def gated_delta_recur(q, k, v, g, beta, state):
  if len(q) >= 8:
    with torch.amp.autocast(q.device.type, enabled=False):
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

def batch_gated_delta(q, k, v, g, beta, states, ctx):
  out = torch.empty_like(v)
  for i, (start, end) in enumerate(pairwise(ctx.q_offsets)):
    span = slice(start, end)
    gdn_id = ctx.gdn_ids[i]
    out[span], state = gated_delta_recur(
      q[span], k[span], v[span], g[span], beta[span], states[gdn_id],
    )
    states[gdn_id].copy_(state)
  return out

def fused_chunk_gdn(
  qkv, z, a, b, A_log, dt_bias, norm_weight, states, ctx, h_kq, h_v, eps,
):
  num_tok = qkv.size(0)
  if num_tok == 0:
    return torch.empty_like(z)
  head_dim = states.size(-1)
  device = qkv.device

  if qkv.is_cuda and qkv.dtype == torch.bfloat16 and head_dim == HEAD_DIM:
    num_chk, chk_starts, chk_lens, seq_chk_off = _get_chunk_meta(ctx, device)
    q_buf = torch.empty((num_chk, h_kq, CHUNK_SIZE, HEAD_DIM),
                        dtype=torch.bfloat16, device=device)
    k_buf = torch.empty_like(q_buf)
    w_buf = torch.empty((num_chk, h_v, CHUNK_SIZE, HEAD_DIM),
                        dtype=torch.bfloat16, device=device)
    u_buf = torch.empty_like(w_buf)
    g_buf = torch.empty((num_chk, h_v, CHUNK_SIZE),
                        dtype=torch.float32, device=device)
    out = torch.empty((num_tok, h_v, HEAD_DIM),
                      dtype=torch.bfloat16, device=device)

    bv = 64 if len(ctx.q_lens) <= 2 else 128
    _wy_prep_kernel(h_kq, h_v)(
      qkv.contiguous(), a.contiguous(), b.contiguous(),
      A_log.contiguous(), dt_bias.contiguous(), chk_starts, chk_lens,
      q_buf, k_buf, w_buf, u_buf, g_buf,
    )
    _fused_h_o_kernel(h_kq, h_v, bv)(
      q_buf, k_buf, w_buf, u_buf, g_buf,
      chk_starts, chk_lens, seq_chk_off, ctx.gdn_ids_t, states, out,
    )
  else:
    qk_dim = h_kq * head_dim
    v_dim = h_v * head_dim
    q, k, v = torch.split(qkv, [qk_dim, qk_dim, v_dim], dim=-1)
    repeat = h_v // h_kq
    q = q.reshape(num_tok, h_kq, head_dim).repeat_interleave(repeat, dim=1)
    k = k.reshape(num_tok, h_kq, head_dim).repeat_interleave(repeat, dim=1)
    v = v.reshape(num_tok, h_v, head_dim)
    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (head_dim ** -0.5)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    beta = b.sigmoid().float()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    out = batch_gated_delta(q, k, v.float(), g, beta, states, ctx).to(qkv.dtype)

  normed = rms_norm_gated(
    out.reshape(-1, head_dim), z.reshape(-1, head_dim), norm_weight, eps,
  )
  return normed.reshape(num_tok, -1)
