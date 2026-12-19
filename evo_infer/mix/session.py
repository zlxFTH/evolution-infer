import math

import torch

from ..engine.drafter import max_draft_len
from ..l_locator import LSession
from ..r_locator import RSession
from . import router as mix_router

class MixSession:
  def __init__(self, mix, prompt_ids, max_new_tokens):
    self.l_sess = LSession(mix.start, prompt_ids, max_new_tokens)
    self.r_sess = RSession(mix.end, prompt_ids, max_new_tokens)

  @property
  def t(self):
    return self.l_sess.t

def _route_copy_candidates(
  mix, ds_seqs, ds_idx, r_meta, r_ends, budget,
  drafts, step_conf, pre_probs, logits_gpu,
):
  s, mx = mix.params.spec, mix.params.mix
  cand_rows, cand_seqs = [], []
  for (seq, l_pos, l_score, top1_score), r in zip(r_meta, r_ends):
    if r - l_pos >= s.min_copy:
      extra = list(seq.tokens[l_pos + 1 : r])[:budget]
      if extra:
        cand_rows.append((ds_idx[seq.id], l_score, top1_score, extra))
        cand_seqs.append((seq, extra))
  if not cand_rows:
    return {}, budget

  with torch.inference_mode():
    feat, r_len, lcp, pre_lcp = mix_router.build_candidate_features(
      cand_rows, drafts, step_conf, pre_probs, logits_gpu,
    )
    scores = mix.router.predict_expected(feat, r_len, lcp, pre_lcp).tolist()

  best_by_id = {}
  for (seq, extra), sc in zip(cand_seqs, scores):
    cur = best_by_id.get(seq.id)
    if cur is None or sc > cur[0]:
      best_by_id[seq.id] = (sc, extra)

  extras = {}
  for seq in ds_seqs:
    hit = best_by_id.get(seq.id)
    if hit is None or budget <= 0:
      continue
    sc, extra = hit
    e_ds = sum(pre_probs[ds_idx[seq.id]])
    if sc - mx.copy_bias > e_ds:
      take = extra[:budget]
      if take:
        extras[seq.id] = take
        budget -= len(take)
  return extras, budget

def propose_mix(
  mix, sessions, list_seq, budget, temperature,
  draft_graph, scheduler, draft_stream,
):
  s, mx = mix.params.spec, mix.params.mix
  extras = {}
  if budget <= 0:
    return extras, {}
  assert temperature == 0.0

  ds_seqs = [
    seq for seq in list_seq
    if seq.max_gen_tokens - seq.num_gen_tokens - 1 > 0
  ]
  if not ds_seqs:
    return extras, {}

  ds_btables = [seq.block_table for seq in ds_seqs]
  ds_ctx = [sessions[seq.id].t for seq in ds_seqs]
  ds_last = [seq.tokens[-1] for seq in ds_seqs]
  dev = mix.params.runtime.device
  draft_stream.wait_stream(torch.cuda.current_stream(dev))
  with torch.cuda.stream(draft_stream):
    pending = draft_graph.launch(ds_btables, ds_ctx, ds_last)

  eligible, l_sessions, next_ids = [], [], []
  for seq in list_seq:
    max_len = max_draft_len(seq, budget)
    sess = sessions[seq.id]
    if max_len + 1 >= s.min_copy and sess.t >= s.min_copy:
      eligible.append(seq)
      l_sessions.append(sess.l_sess)
      next_ids.append(seq.tokens[-1])

  tops = (
    mix.start.locate_batch(l_sessions, next_ids, mx.top_k) if eligible else []
  )
  th_logit = math.log(mx.start_threshold / (1.0 - mx.start_threshold))
  r_sessions, r_starts, r_maxs, r_meta = [], [], [], []
  for seq, top in zip(eligible, tops):
    if not top:
      continue
    top1_score = top[0][1]
    max_len = max_draft_len(seq, budget)
    sess = sessions[seq.id]
    for l_pos, l_score in top:
      if (
        l_score <= th_logit
        or max_len + 1 < s.min_copy
        or sess.t - l_pos < s.min_copy
      ):
        continue
      r_sessions.append(sess.r_sess)
      r_starts.append(l_pos)
      r_maxs.append(max_len)
      r_meta.append((seq, l_pos, l_score, top1_score))
  r_ends = (
    mix.end.locate_batch(r_sessions, r_starts, r_maxs) if r_sessions else []
  )

  drafts, pre_probs, step_conf, logits_gpu = draft_graph.wait(
    pending, draft_stream,
  )
  ds_idx = {seq.id: i for i, seq in enumerate(ds_seqs)}
  if r_meta:
    extras, budget = _route_copy_candidates(
      mix, ds_seqs, ds_idx, r_meta, r_ends, budget,
      drafts, step_conf, pre_probs, logits_gpu,
    )

  non_copy = [
    seq for seq in ds_seqs
    if seq.id not in extras and max_draft_len(seq, budget) > 0
  ]
  if non_copy and budget > 0:
    nc_probs = [pre_probs[ds_idx[seq.id]] for seq in non_copy]
    nc_max = [max_draft_len(seq, budget) for seq in non_copy]
    used_draft = sum(len(v) for v in extras.values())
    ds_lens = scheduler.schedule(
      nc_probs, nc_max, already_eager=bool(extras), used_draft=used_draft,
    )
    for seq, length in zip(non_copy, ds_lens):
      take = min(length, budget)
      if take > 0:
        extras[seq.id] = list(drafts[ds_idx[seq.id]][:take])
        budget -= take
  return extras, {}
