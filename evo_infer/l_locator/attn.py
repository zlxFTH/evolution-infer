import math

import torch
from torch import nn
import torch.nn.functional as F

from ..ops.rope import ROPE_BASE, apply_interleaved_rope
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
    shape    = (capacity, cfg.n_kv_heads, d // cfg.n_heads)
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

    n_prompt  = max(0, min(len(ids), self.prompt_len - start))
    generated = ids[n_prompt :]
    if torch.is_tensor(generated):
      generated = generated.tolist()
    self.index.extend(generated)

  @torch.no_grad()
  def locate(self, next_id):
    cands = self.index.candidates(next_id)
    t     = self.t
    return self.model.locate(self.k[: t], self.v[: t], t, cands, self.last_q)

  @torch.no_grad()
  def locate_topk(self, candidates, top_r, threshold):
    t = self.t
    return self.model.locate_topk(
      self.k[: t], self.v[: t], t, candidates, self.last_q, top_r, threshold,
    )

class CrossAttn(nn.Module):
  def __init__(self, d, n_heads, n_kv_heads):
    super().__init__()

    self.n_heads    = n_heads
    self.n_kv_heads = n_kv_heads
    self.head_dim   = d // n_heads

    self.norm   = RMSNorm(d)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn    = GatedMLP(d, d * 2, d)

  # s: (m, d), pos: (m,), k_win/v_win: (m, kv_h, w, hd), mask: (m, 1, 1, w)
  def forward(self, s, pos, k_win, v_win, mask):
    m, d  = s.shape
    h, hd = self.n_heads, self.head_dim

    q = self.q_proj(self.norm(s)).view(m, h, hd)
    q = apply_interleaved_rope(q, pos[:, None], ROPE_BASE)[:, :, None, :]
    out = F.scaled_dot_product_attention(
      q, k_win, v_win, attn_mask=mask, enable_gqa=True,
    )
    s = s + self.o_proj(out.reshape(m, d))
    return s + self.ffn(s)

class LLocator(nn.Module):
  def __init__(self, params):
    super().__init__()

    s, l   = params.spec, params.l_locator
    d      = s.locator_dim
    hd     = d // l.n_heads
    kv_dim = l.n_kv_heads * hd

    assert d % l.n_heads == 0 and hd % 2 == 0 and l.n_heads % l.n_kv_heads == 0

    self.params        = params
    self.src_encoder   = FeatureEncoder(params, d)
    self.query_encoder = FeatureEncoder(params, d)
    self.kv_norm       = RMSNorm(d)
    self.k_proj        = nn.Linear(d, kv_dim, bias=False)
    self.v_proj        = nn.Linear(d, kv_dim, bias=False)
    self.meta_proj     = nn.Linear(2, d, bias=False)
    self.blocks        = nn.ModuleList(
      CrossAttn(d, l.n_heads, l.n_kv_heads) for _ in range(l.n_layers)
    )
    self.start_head = GatedMLP(2 * d, d, 1)

  # hidden: 4 * list[(n, d_model)]
  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  # hidden: 4 * list[(n, d_model)]
  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def project_kv(self, x, start_pos):
    cfg = self.params.l_locator
    hd  = self.params.spec.locator_dim // cfg.n_heads
    h   = self.kv_norm(x)
    k   = self.k_proj(h).view(-1, cfg.n_kv_heads, hd)
    v   = self.v_proj(h).view(-1, cfg.n_kv_heads, hd)
    pos = torch.arange(start_pos, start_pos + x.size(0), device=x.device)
    return apply_interleaved_rope(k, pos[:, None], ROPE_BASE), v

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

  def forward_scores(self, k, v, pos, ov, t, q):
    meta = torch.stack(
      (ov.to(q.dtype).log1p(), (t - pos).clamp_min(1).to(q.dtype).log()),
      dim=-1,
    )
    s = q + self.meta_proj(meta)
    k_win, v_win, mask = self._window(k, v, pos, t)
    for block in self.blocks:
      s = block(s, pos, k_win, v_win, mask)
    return self.start_head(torch.cat((s, q.expand_as(s)), dim=-1)).squeeze(-1)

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
      return {"val": x.new_zeros(()), "ptr": x.new_zeros(())}

    k, v   = self.project_kv(x, 0)
    pos_t  = torch.tensor(pos, dtype=torch.long, device=dev)
    ov_t   = torch.tensor(ov, dtype=torch.long, device=dev)
    t_t    = torch.tensor(ts, dtype=torch.long, device=dev)
    q_t    = q[torch.tensor(q_idx, dtype=torch.long, device=dev)]
    scores = self.forward_scores(k, v, pos_t, ov_t, t_t, q_t)
    len_t  = torch.tensor(lens, dtype=torch.long, device=dev)

    val_loss = x.new_zeros(())
    ptr_loss = x.new_zeros(())
    for a, b in spans:
      if a == b:
        continue
      s = scores[a : b].float()
      m = len_t[a : b]

      is_pos = m >= min_copy
      if is_pos.any():
        sp       = s[is_pos]
        val_loss = val_loss + F.binary_cross_entropy_with_logits(
          sp, torch.ones_like(sp),
        )
      is_neg = ~is_pos
      if is_neg.any():
        sn = s[is_neg]
        w  = 0.5 * (sn.new_full(sn.shape, 1.0 / sn.numel()) + sn.softmax(0))
        val_loss = val_loss + (
          w.detach() * F.binary_cross_entropy_with_logits(
            sn, torch.zeros_like(sn), reduction="none",
          )
        ).sum()

      best = m.max()
      if best >= min_copy and s.numel() > 1:
        opt      = m == best
        ptr_loss = ptr_loss + (
          torch.logsumexp(s, dim=0) - torch.logsumexp(s[opt], dim=0)
        )

    return {"val": val_loss, "ptr": ptr_loss}

  @torch.no_grad()
  def locate(self, k, v, t, candidates, q):
    if not candidates:
      return None
    pos, ov = k.new_tensor(candidates, dtype=torch.long).T
    t_t     = pos.new_full(pos.shape, t)
    scores  = self.forward_scores(k, v, pos, ov, t_t, q)
    thresh  = _threshold_logit(self.params.l_locator.start_threshold)
    best    = int(scores.argmax().item())
    return candidates[best][0] if scores[best].item() > thresh else None

  @torch.no_grad()
  def locate_topk(self, k, v, t, candidates, q, top_r, threshold):
    if not candidates:
      return 0.0, []
    pos, ov = k.new_tensor(candidates, dtype=torch.long).T
    t_t     = pos.new_full(pos.shape, t)
    scores  = self.forward_scores(k, v, pos, ov, t_t, q)
    thresh  = _threshold_logit(threshold)
    keep    = (scores > thresh).nonzero().squeeze(-1)
    if not keep.numel():
      return 0.0, []
    vals, idx = scores[keep].topk(min(top_r, keep.numel()))
    picked    = keep[idx].tolist()
    p_copy    = float(vals[0].sigmoid().item())
    return p_copy, [
      (candidates[i][0], val) for i, val in zip(picked, vals.tolist())
    ]
