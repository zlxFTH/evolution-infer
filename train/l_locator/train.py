from bisect import bisect_right
from collections import defaultdict

import torch
import torch.nn.functional as F

from evo_infer.l_locator.index import StartIndex
from ..utils.data import conversation_spans, copy_positions, row_turns
from ..utils.locator import backward_chunks
from ..utils.ops import (
  ROPE_BASE, apply_interleaved_rope, fused_add_rms_norm, gated_mlp, rms_norm,
)

MAX_POS_PER_ROW    = 48
MIN_NEG_PER_ROW    = 16
L_LABEL_BATCH_SIZE = 16

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def _has_copy(tokens, positions, t, turn_end, min_copy):
  if t + min_copy > turn_end:
    return False
  count = bisect_right(positions, t - min_copy)
  pat   = tokens[t : t + min_copy]
  for pos in positions[: count]:
    if tokens[pos : pos + min_copy] == pat:
      return True
  return False

def l_labels(row, rng, min_copy):
  tokens, spans, copy_segs = conversation_spans(row)
  pos_ts, hard_ts = set(), set()
  for t, l, r in copy_positions(copy_segs, min_copy):
    pos_ts.add(t)
    end = t + (r - l)
    hard_ts.update(range(end - min_copy + 1, end + 1))

  positions = defaultdict(list)
  for pos, tok in enumerate(tokens):
    positions[tok].append(pos)

  pos, hard_pool, ord_pool = [], [], []
  for start, end in spans:
    for t in range(start, end):
      ps = positions[tokens[t]]
      if ps[0] > t - min_copy:
        continue
      if t in pos_ts:
        if _has_copy(tokens, ps, t, end, min_copy):
          pos.append((t, end, 1))
      elif t in hard_ts:
        if not _has_copy(tokens, ps, t, end, min_copy):
          hard_pool.append((t, end, 0))
      else:
        ord_pool.append((t, end))

  if len(pos) > MAX_POS_PER_ROW:
    pos = rng.sample(pos, MAX_POS_PER_ROW)

  num_neg  = max(len(pos), MIN_NEG_PER_ROW)
  num_hard = min(len(hard_pool), num_neg // 2)
  rng.shuffle(hard_pool)
  neg      = hard_pool[: num_hard]

  need = num_neg - len(neg)
  if need > 0 and ord_pool:
    rng.shuffle(ord_pool)
    for t, end in ord_pool:
      if not _has_copy(tokens, positions[tokens[t]], t, end, min_copy):
        neg.append((t, end, 0))
        if len(neg) >= num_neg:
          break

  if len(neg) < num_neg and len(hard_pool) > num_hard:
    neg.extend(hard_pool[num_hard : num_hard + num_neg - len(neg)])

  return tokens, pos + neg

def match_length(tokens, pos, t, limit):
  length = 0
  while length < limit and tokens[pos + length] == tokens[t + length]:
    length += 1
  return length

def build_candidates(tokens, prompt_len, labels, min_copy, max_len):
  index = StartIndex(tokens[: prompt_len], min_copy)
  rows  = [None] * len(labels)
  for i in sorted(range(len(labels)), key=lambda idx: labels[idx][0]):
    t, turn_end, _ = labels[i]
    index.extend(tokens[index.t : t])
    cands = index.candidates(tokens[t])
    pos   = [p for p, _ in cands]
    ov    = [o for _, o in cands]
    lens  = [
      match_length(tokens, p, t, min(t - p, turn_end - t, max_len))
      for p in pos
    ]
    rows[i] = (pos, ov, lens)
  return rows

def make_l_item(min_copy, right_window):
  def build(row, rng):
    tokens, labels = l_labels(row, rng, min_copy)
    if not labels:
      return None
    p_len = prompt_length(row)
    cands = build_candidates(tokens, p_len, labels, min_copy, right_window)
    return {"tokens": tokens, "labels": labels, "candidates": cands}

  return build

def l_project_kv(locator, x, start_pos):
  cfg = locator.params.l_locator
  hd  = locator.params.spec.locator_dim // cfg.num_heads
  pos = torch.arange(start_pos, start_pos + x.size(0), device=x.device)
  h   = rms_norm(x, locator.kv_norm.weight, locator.kv_norm.eps)
  k   = locator.k_proj(h).view(-1, cfg.num_heads, hd)
  v   = locator.v_proj(h).view(-1, cfg.num_heads, hd)
  return apply_interleaved_rope(k, pos[:, None], ROPE_BASE), v

def _l_cross_attn(block, s, pos, k_win, v_win, mask):
  m, d  = s.shape
  h, hd = block.num_heads, block.head_dim
  q     = block.q_proj(rms_norm(s, block.norm.weight, block.norm.eps))
  q     = apply_interleaved_rope(
    q.view(m, h, hd), pos[:, None], ROPE_BASE,
  )[:, :, None, :]
  out   = F.scaled_dot_product_attention(q, k_win, v_win, attn_mask=mask)
  z, s  = fused_add_rms_norm(
    block.o_proj(out.reshape(m, d)), s,
    block.ffn.norm.weight, block.ffn.norm.eps,
  )
  return s + block.ffn.down(F.silu(block.ffn.gate(z)) * block.ffn.up(z))

def l_forward_scores(locator, k, v, pos, ov, t, q):
  w      = locator.params.l_locator.right_window
  offs   = torch.arange(w, device=k.device)
  win    = pos[:, None] + offs[None, :]
  ok     = win < t[:, None]
  safe   = win.minimum(t[:, None] - 1)
  k_win  = k[safe].transpose(1, 2)
  v_win  = v[safe].transpose(1, 2)
  mask   = ok[:, None, None, :]
  meta   = torch.stack(
    (ov.to(q.dtype).log1p(), (t - pos).clamp_min(1).to(q.dtype).log()),
    dim=-1,
  )
  s = q + locator.meta_proj(meta)
  for block in locator.blocks:
    s = _l_cross_attn(block, s, pos, k_win, v_win, mask)
  return gated_mlp(
    locator.start_head, torch.cat((s, q.expand_as(s)), dim=-1),
  ).squeeze(-1)

def l_loss(locator, x, labels, q, candidates):
  min_copy = locator.params.spec.min_copy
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

  k, v   = l_project_kv(locator, x, 0)
  pos_t  = torch.tensor(pos, dtype=torch.long, device=dev)
  ov_t   = torch.tensor(ov, dtype=torch.long, device=dev)
  t_t    = torch.tensor(ts, dtype=torch.long, device=dev)
  q_t    = q[torch.tensor(q_idx, dtype=torch.long, device=dev)]
  scores = l_forward_scores(locator, k, v, pos_t, ov_t, t_t, q_t)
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

def backward_l(locator, x, q, labels, candidates, n, batch_size):
  def loss_fn(f, y, qc, sl):
    return l_loss(locator, f, y, qc, candidates[sl])

  return backward_chunks(x, q, labels, n, batch_size, loss_fn)
