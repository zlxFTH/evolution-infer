import math

import torch
from torch import nn
import torch.nn.functional as F

from ..ops.activation import silu_and_mul
from ..ops.norm import fused_add_rms_norm
from ..ops.rope import ROPE_BASE, apply_interleaved_rope
from ..params import RMS_NORM_EPS
from ..utils.encoder import FeatureEncoder
from ..utils.index import StartIndex
from ..utils.mlp import GatedMLP
from ..utils.norm import RMSNorm

def _threshold_logit(threshold):
  return math.log(threshold / (1.0 - threshold))

class LSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model      = model
    self.prompt_len = len(prompt_ids)
    self.t          = 0
    self.last_q     = None

    cfg      = model.params.l_locator
    d        = model.params.spec.locator_dim
    weight   = model.src_encoder.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    shape    = (capacity, cfg.num_heads, d // cfg.num_heads)
    self.k   = weight.new_empty(shape)
    self.v   = weight.new_empty(shape)

    ids = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else prompt_ids
    self.index = StartIndex(ids, model.params.spec.min_copy)

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.t
    end   = start + len(ids)

    x    = self.model.encode_src(hidden)
    k, v = self.model.project_kv(x, start)
    q    = self.model.encode_query([h[-1 :] for h in hidden])

    self.k[start : end] = k
    self.v[start : end] = v
    self.t              = end
    self.last_q         = q

    num_prompt = max(0, min(len(ids), self.prompt_len - start))
    generated  = ids[num_prompt :]
    if torch.is_tensor(generated):
      generated = generated.tolist()
    self.index.extend(generated)

  @torch.no_grad()
  def locate(self, next_id, top_k):
    cands = self.index.candidates(next_id)
    if not cands:
      return []
    return self.model.locate(
      self.k[: self.t], self.v[: self.t], cands, self.last_q, top_k,
    )

class CrossAttn(nn.Module):
  def __init__(self, d, num_heads):
    super().__init__()

    self.num_heads = num_heads
    self.head_dim  = d // num_heads

    self.norm   = RMSNorm(d, RMS_NORM_EPS)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn    = GatedMLP(d, d * 2, d)

  # s: (m, d), pos: (m,), k_win/v_win: (m, h, w, hd), mask: (m, 1, 1, w)
  def forward(self, s, pos, k_win, v_win, mask):
    m, d  = s.shape
    h, hd = self.num_heads, self.head_dim

    q   = self.q_proj(self.norm(s)).view(m, h, hd)
    q   = apply_interleaved_rope(q, pos[:, None], ROPE_BASE)[:, :, None, :]
    out = F.scaled_dot_product_attention(q, k_win, v_win, attn_mask=mask)
    z, s = fused_add_rms_norm(
      self.o_proj(out.reshape(m, d)), s,
      self.ffn.norm.weight, self.ffn.norm.eps,
    )
    return s + self.ffn.down(silu_and_mul(self.ffn.gate(z), self.ffn.up(z)))

class LLocator(nn.Module):
  def __init__(self, params):
    super().__init__()

    s, l = params.spec, params.l_locator
    d    = s.locator_dim
    hd   = d // l.num_heads

    assert d % l.num_heads == 0 and hd % 2 == 0

    self.params        = params
    self.src_encoder   = FeatureEncoder(params, d)
    self.query_encoder = FeatureEncoder(params, d)
    self.kv_norm       = RMSNorm(d, RMS_NORM_EPS)
    self.k_proj        = nn.Linear(d, d, bias=False)
    self.v_proj        = nn.Linear(d, d, bias=False)
    self.meta_proj     = nn.Linear(2, d, bias=False)
    self.blocks        = nn.ModuleList(
      CrossAttn(d, l.num_heads) for _ in range(l.num_layers)
    )
    self.start_head = GatedMLP(2 * d, d, 1)
    self._kv_key    = None
    self._kv_w      = None

  def _packed_kv(self):
    k, v = self.k_proj.weight, self.v_proj.weight
    key  = (
      k.data_ptr(), v.data_ptr(),
      -1 if k.is_inference() else k._version,
      -1 if v.is_inference() else v._version,
    )
    if self._kv_key != key:
      self._kv_w   = torch.cat((k, v), dim=0)
      self._kv_key = key
    return self._kv_w

  # hidden: 4 * list[(n, d_model)]
  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  # hidden: 4 * list[(n, d_model)]
  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def _project_kv(self, x, pos):
    cfg = self.params.l_locator
    hd  = self.params.spec.locator_dim // cfg.num_heads
    h   = self.kv_norm(x)
    if not torch.is_grad_enabled():
      kv   = F.linear(h, self._packed_kv()).view(-1, 2, cfg.num_heads, hd)
      k, v = kv[:, 0], kv[:, 1]
      return apply_interleaved_rope(k, pos[:, None], ROPE_BASE), v
    k = self.k_proj(h).view(-1, cfg.num_heads, hd)
    v = self.v_proj(h).view(-1, cfg.num_heads, hd)
    return apply_interleaved_rope(k, pos[:, None], ROPE_BASE), v

  def project_kv(self, x, start_pos):
    pos = torch.arange(start_pos, start_pos + x.size(0), device=x.device)
    return self._project_kv(x, pos)

  def _window(self, k, v, pos, t):
    w    = self.params.l_locator.right_window
    offs = torch.arange(w, device=k.device)
    win  = pos[:, None] + offs[None, :]
    ok   = win < t[:, None]
    safe = win.minimum(t[:, None] - 1)
    return (
      k[safe].transpose(1, 2),
      v[safe].transpose(1, 2),
      ok[:, None, None, :],
    )

  def _score_windows(self, k_win, v_win, mask, pos, ov, t, q):
    meta = torch.stack(
      (ov.to(q.dtype).log1p(), (t - pos).clamp_min(1).to(q.dtype).log()),
      dim=-1,
    )
    s = q + self.meta_proj(meta)
    for block in self.blocks:
      s = block(s, pos, k_win, v_win, mask)
    return self.start_head(torch.cat((s, q.expand_as(s)), dim=-1)).squeeze(-1)

  def forward_scores(self, k, v, pos, ov, t, q):
    k_win, v_win, mask = self._window(k, v, pos, t)
    return self._score_windows(k_win, v_win, mask, pos, ov, t, q)

  def loss(self, x, labels, q, candidates):
    min_copy = self.params.spec.min_copy
    dev      = x.device

    q_idx, pos, ov, lens, ts, spans = [], [], [], [], [], []
    off = 0
    for i, ((t, _, _), (ps, ovs, ls)) in enumerate(zip(labels, candidates)):
      n = len(ps)
      spans.append((off, off + n))
      if not n:
        continue
      q_idx.extend([i] * n)
      pos.extend(ps)
      ov.extend(ovs)
      lens.extend(ls)
      ts.extend([t] * n)
      off += n

    if not pos:
      return {
        "pos": x.new_zeros(()), "neg": x.new_zeros(()), "rank": x.new_zeros(()),
      }

    k, v   = self.project_kv(x, 0)
    pos_t  = torch.tensor(pos, dtype=torch.long, device=dev)
    ov_t   = torch.tensor(ov, dtype=torch.long, device=dev)
    t_t    = torch.tensor(ts, dtype=torch.long, device=dev)
    q_t    = q[torch.tensor(q_idx, dtype=torch.long, device=dev)]
    scores = self.forward_scores(k, v, pos_t, ov_t, t_t, q_t)
    len_t  = torch.tensor(lens, dtype=torch.long, device=dev)

    pos_loss  = x.new_zeros(())
    neg_loss  = x.new_zeros(())
    rank_loss = x.new_zeros(())
    for (a, b), (_, _, ls) in zip(spans, candidates):
      if a == b:
        continue
      s = scores[a : b].float()
      m = len_t[a : b]

      if any(v < min_copy for v in ls):
        neg_loss = neg_loss + F.softplus(
          torch.logsumexp(s[m < min_copy], dim=0),
        )

      tiers = sorted({v for v in ls if v >= min_copy})
      if not tiers:
        continue

      pos_loss = pos_loss + F.softplus(
        -torch.logsumexp(s[m == tiers[-1]], dim=0),
      )
      for v in tiers:
        if any(u < v for u in ls):
          rank_loss = rank_loss + (
            torch.logsumexp(s[m <= v], dim=0)
            - torch.logsumexp(s[m == v], dim=0)
          )

    return {"pos": pos_loss, "neg": neg_loss, "rank": rank_loss}

  # candidates: list[(pos, ov) * M]
  @torch.no_grad()
  def locate(self, k, v, candidates, q, top_k):
    if not candidates:
      return []
    pos, ov = k.new_tensor(candidates, dtype=torch.long).T
    t_t     = pos.new_full(pos.shape, len(k))
    scores  = self.forward_scores(k, v, pos, ov, t_t, q)
    thresh  = _threshold_logit(self.params.l_locator.start_threshold)
    if float(scores.max().item()) <= thresh:
      return []
    vals, idx = scores.topk(min(top_k, scores.numel()))
    return [
      (candidates[i][0], val) for i, val in zip(idx.tolist(), vals.tolist())
    ]

  @torch.no_grad()
  def locate_batch(self, sessions, next_ids, top_k):
    if not sessions:
      return []
    if len(sessions) == 1:
      return [sessions[0].locate(next_ids[0], top_k)]

    out    = [[] for _ in sessions]
    active = []
    pos_l, ov_l, t_l = [], [], []
    off = 0
    for idx, (sess, next_id) in enumerate(zip(sessions, next_ids)):
      cands = sess.index.candidates(next_id)
      if not cands:
        continue
      n = len(cands)
      active.append((idx, cands, sess, off, off + n))
      pos_l.extend(p for p, _ in cands)
      ov_l.extend(o for _, o in cands)
      t_l.extend([sess.t] * n)
      off += n
    if not active:
      return out

    ref  = active[0][2].k
    dev  = ref.device
    cfg  = self.params.l_locator
    w    = cfg.right_window
    nh   = cfg.num_heads
    d    = self.params.spec.locator_dim
    hd   = d // nh

    meta = torch.tensor((pos_l, ov_l, t_l), dtype=torch.long, device=dev)
    pos, ov, t_t = meta[0], meta[1], meta[2]
    offs = torch.arange(w, device=dev)
    win  = pos[:, None] + offs[None, :]
    ok   = win < t_t[:, None]
    safe = win.minimum(t_t[:, None] - 1)

    k_win = ref.new_empty((off, w, nh, hd))
    v_win = ref.new_empty((off, w, nh, hd))
    q_all = ref.new_empty((off, d))
    for _, _, sess, a, b in active:
      flat = safe[a : b].reshape(-1)
      torch.index_select(sess.k, 0, flat, out=k_win[a : b].view(-1, nh, hd))
      torch.index_select(sess.v, 0, flat, out=v_win[a : b].view(-1, nh, hd))
      q_all[a : b] = sess.last_q

    scores = self._score_windows(
      k_win.transpose(1, 2), v_win.transpose(1, 2), ok[:, None, None, :],
      pos, ov, t_t, q_all,
    ).tolist()
    thresh = _threshold_logit(cfg.start_threshold)
    for idx, cands, _, a, b in active:
      sub = scores[a : b]
      if max(sub) <= thresh:
        continue
      ranked = sorted(
        ((cands[j][0], sc) for j, sc in enumerate(sub)),
        key=lambda item: item[1], reverse=True,
      )
      out[idx] = ranked[: top_k]
    return out

@torch.no_grad()
def commit_l_batch(model, sessions, ids_list, hidden, spans, last_idx):
  x_all = model.encode_src(hidden)
  q_all = model.encode_query([h[last_idx] for h in hidden])
  pos   = torch.tensor(
    [
      p for sess, (s, e) in zip(sessions, spans)
      for p in range(sess.t, sess.t + e - s)
    ],
    dtype=torch.long, device=x_all.device,
  )
  k_all, v_all = model._project_kv(x_all, pos)
  for i, (sess, ids, (s, e)) in enumerate(zip(sessions, ids_list, spans)):
    start, end = sess.t, sess.t + e - s
    sess.k[start : end] = k_all[s : e]
    sess.v[start : end] = v_all[s : e]
    sess.t              = end
    sess.last_q         = q_all[i : i + 1]
    num_prompt = max(0, min(len(ids), sess.prompt_len - start))
    generated  = ids[num_prompt :]
    if torch.is_tensor(generated):
      generated = generated.tolist()
    sess.index.extend(generated)
