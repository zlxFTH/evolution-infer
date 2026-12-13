import math

import torch

from .. import dspark
from ..l_locator import LSession
from ..r_locator import RSession

def _future_lcp(tokens, pos_a, pos_b, max_len):
  k = 0
  while k < max_len and tokens[pos_a + 1 + k] == tokens[pos_b + 1 + k]:
    k += 1
  return k

def _build_agree(tokens, top, probs, best_i, max_extra, device):
  if max_extra <= 0:
    return torch.empty(0, device=device, dtype=torch.float32)
  l_star = top[best_i][0]
  agree  = torch.zeros(max_extra, device=device, dtype=torch.float32)
  for (pos, _), prob in zip(top, probs.tolist()):
    lcp = max_extra if pos == l_star else _future_lcp(
      tokens, pos, l_star, max_extra,
    )
    if lcp > 0:
      agree[: lcp] += prob
  return agree

class MixSession:
  def __init__(self, mix, prompt_ids, max_new_tokens, d_cache):
    self.mix     = mix
    self.params  = mix.params
    self.t       = 0
    self.l_sess  = LSession(mix.start, prompt_ids, max_new_tokens)
    self.r_sess  = RSession(mix.end, prompt_ids, max_new_tokens)
    self.d_sess  = (
      dspark.Session(mix.draft, len(prompt_ids), max_new_tokens)
      if d_cache is None else None
    )
    self.d_cache = d_cache if d_cache is not None else self.d_sess.cache

  @torch.no_grad()
  def commit(self, ids, hiddens):
    if not len(ids):
      return
    self.l_sess.commit(ids, hiddens)
    self.r_sess.commit(hiddens)
    self.d_sess.commit(hiddens)
    self.t = self.d_sess.t

  def locate(self, next_id):
    return self.l_sess.locate(next_id, self.params.mix.top_r)

  def locate_utility(self, l, p_copy, agree, verify_probs, max_draft_len):
    r = self.r_sess
    return self.mix.end.locate_utility(
      r.x[: r.t], l, r.last_q, p_copy, agree, verify_probs, max_draft_len,
    )

def _try_copy_known_prefix(
  mix, embed_tokens, lm_head, seq, sess, top, max_len,
):
  s, ds, mx = mix.params.spec, mix.params.dspark, mix.params.mix
  top       = [(pos, sc) for pos, sc in top if sess.t - pos >= s.min_copy]
  if not top:
    return None
  d_cache = sess.d_cache
  btable  = seq.block_table if sess.d_sess is None else sess.d_sess.block_table
  dev     = d_cache.k[0].device
  p_copy  = 1.0 / (1.0 + math.exp(-top[0][1]))

  if len(top) == 1:
    l_star    = top[0][0]
    agree     = None
    max_extra = min(sess.t - l_star - 1, max_len)
    w         = min(ds.mix_size, max_extra)
    if w >= 1:
      pref = torch.tensor(
        seq.token_ids[l_star : l_star + 1 + w], dtype=torch.long, device=dev,
      )
      v_probs = mix.draft.verify_prefix(
        d_cache, btable, sess.t, pref, embed_tokens, lm_head,
      )
    else:
      v_probs = None
  else:
    win = min(ds.mix_size, max_len)
    branches = [
      seq.token_ids[pos + 1 : min(sess.t, pos + 1 + win)] for pos, _ in top
    ]
    b_scores, b_probs = mix.draft.evaluate_branches(
      d_cache, btable, sess.t, seq.token_ids[-1], branches,
      embed_tokens, lm_head,
    )
    fine_logits = torch.tensor(
      [sc for _, sc in top], device=dev, dtype=torch.float32,
    )
    probs     = (fine_logits + b_scores).softmax(dim=0)
    best_i    = int(probs.argmax().item())
    l_star    = top[best_i][0]
    max_extra = min(sess.t - l_star - 1, max_len)
    agree     = _build_agree(
      seq.token_ids, top, probs, best_i, max_extra, dev,
    )
    v_probs = b_probs[best_i]
    want_w  = min(ds.mix_size, max_extra)
    have_w  = v_probs.numel()
    alive   = (
      have_w == 0
      or float(v_probs.cumprod(0)[-1].item()) >= mx.early_stop_eps
    )
    branch_ok = (
      have_w < max_extra and float(agree[have_w]) >= mx.branch_threshold
    )
    if want_w > have_w and alive and branch_ok:
      pref = torch.tensor(
        seq.token_ids[l_star : l_star + 1 + want_w],
        dtype=torch.long, device=dev,
      )
      v_probs = mix.draft.verify_prefix(
        d_cache, btable, sess.t, pref, embed_tokens, lm_head,
      )

  copy_d, copy_util = sess.locate_utility(
    l_star, p_copy, agree, v_probs, max_len,
  )
  if copy_d >= s.min_copy - 1 and copy_util > 1.0:
    return list(seq.token_ids[l_star + 1 : l_star + 1 + copy_d])
  return None

def propose_mix(
  mix, embed_tokens, lm_head, sessions, seqs, budget, block_manager, reserve,
  temperature,
):
  s, mx = mix.params.spec, mix.params.mix
  extras, draft_probs = {}, {}
  need_draft = []

  eligible, l_sessions, next_ids = [], [], []
  for seq in seqs:
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    sess    = sessions[seq.seq_id]
    if max_len > 0 and max_len + 1 >= s.min_copy and sess.t >= s.min_copy:
      eligible.append(seq.seq_id)
      l_sessions.append(sess.l_sess)
      next_ids.append(seq.token_ids[-1])
  tops = dict(zip(
    eligible, mix.start.locate_batch(l_sessions, next_ids, mx.top_r),
  ))

  for seq in seqs:
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    if max_len <= 0:
      continue
    sess = sessions[seq.seq_id]
    top  = tops.get(seq.seq_id, []) if max_len + 1 >= s.min_copy else []
    if top:
      copy_draft = _try_copy_known_prefix(
        mix, embed_tokens, lm_head, seq, sess, top, max_len,
      )
      if copy_draft:
        extra, budget = reserve(seq, copy_draft, budget, block_manager)
        if extra:
          extras[seq.seq_id] = extra
        continue
    need_draft.append(seq)

  if not need_draft or budget <= 0:
    return extras, draft_probs, budget
  first   = sessions[need_draft[0].seq_id]
  d_cache = first.d_cache
  btables = [
    seq.block_table if sessions[seq.seq_id].d_sess is None
    else sessions[seq.seq_id].d_sess.block_table
    for seq in need_draft
  ]
  ctx_lens = [sessions[seq.seq_id].t for seq in need_draft]
  last_ids = [seq.token_ids[-1] for seq in need_draft]
  drafts, conf_probs, probs = mix.draft.draft(
    d_cache, btables, ctx_lens, last_ids, embed_tokens, lm_head, temperature,
  )
  max_lens = [
    max(0, seq.max_gen_tokens - seq.num_gen_tokens - 1) for seq in need_draft
  ]
  sched   = dspark.Scheduler(mix.params)
  lengths = sched.schedule(conf_probs, max_lens)
  for row, (seq, draft, length) in enumerate(zip(need_draft, drafts, lengths)):
    if budget <= 0:
      break
    extra, budget = reserve(seq, list(draft[: length]), budget, block_manager)
    if extra:
      extras[seq.seq_id] = extra
      if probs is not None:
        draft_probs[seq.seq_id] = probs[row, : len(extra)]
  return extras, draft_probs, budget
