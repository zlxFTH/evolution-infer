from ..dspark.scheduler import mix_totals
from ..engine.drafter import max_draft_len
from ..l_locator import LSession
from ..r_locator import RSession

class MixSession:
  def __init__(self, mix, prompt_ids, max_new_tokens):
    self.l_sess = LSession(mix.start, prompt_ids, max_new_tokens)
    self.r_sess = RSession(mix.end, prompt_ids, max_new_tokens)

  @property
  def t(self):
    return self.l_sess.t

def _ds_action(row, n):
  return n, sum(row[:n]), row[n - 1] if n else 1.0

def _rates(scheduler, batch, plan, i):
  others = (action for j, action in enumerate(plan) if j != i)
  used, accepted, failed, clean = mix_totals(batch, others)

  def rate(n, e, f):
    return scheduler.mix_rate(
      used + n, accepted + e, failed + 1.0 - f, clean * f,
    )

  return used, rate

def _select_mix(scheduler, probs, limits, options, batch, budget):
  copies, picks, dual = {}, {}, {}
  lens = scheduler.schedule_mix(probs, limits, batch, budget, copies)
  if not options:
    return picks, lens, dual

  plan = [_ds_action(row, n) for row, n in zip(probs, lens)]
  for i in sorted(options):
    choices = options[i]
    used, rate = _rates(scheduler, batch, plan, i)
    best = rate(*plan[i])
    for choice in choices:
      _, n, e, f, _ = choice
      if n > limits[i] or used + n > budget:
        continue
      val = rate(n, e, f)
      if val > best:
        best = val
        picks[i] = choice
        plan[i] = copies[i] = (n, e, f)

  if copies:
    lens = scheduler.schedule_mix(probs, limits, batch, budget, copies)

  slots = scheduler.params.scheduler.max_seqs - batch
  if slots <= 0:
    return picks, lens, dual
  if copies:
    for i, n in enumerate(lens):
      if i not in copies:
        plan[i] = _ds_action(probs[i], n)

  picked = set()
  while slots:
    best = scheduler.mix_rate(*mix_totals(batch, plan))
    winner = None
    for i in sorted(options):
      if i in picked:
        continue
      row = probs[i]
      cap = min(len(row), limits[i])
      used, rate = _rates(scheduler, batch, plan, i)
      for choice in options[i]:
        _, n, e, f, lcp = choice
        if n > min(limits[i], budget - used) or lcp >= n:
          continue
        tot_e = e
        for d in range(lcp + 1, min(cap, budget - used - n - 1) + 1):
          tot_e += row[d - 1]
          val = rate(n + d + 1, tot_e, f)
          if val > best:
            best, winner = val, (i, choice, d, (n + d + 1, tot_e, f))
    if winner is None:
      break
    i, choice, d, action = winner
    picked.add(i)
    picks[i] = choice
    dual[i] = d
    plan[i] = action
    slots -= 1
  return picks, lens, dual

def propose_mix(drafter, list_seq, budget, temperature):
  mix, sessions = drafter.model, drafter.states
  scheduler = drafter.conf_scheduler
  s, mx = mix.params.spec, mix.params.mix
  if s.max_batch_draft > 0:
    budget = min(budget, s.max_batch_draft)
  if budget <= 0:
    drafter.flush()
    return {}, {}
  assert temperature == 0.0

  ds_seqs = [
    seq for seq in list_seq
    if seq.max_gen_tokens - seq.num_gen_tokens - 1 > 0
  ]
  if not ds_seqs:
    drafter.flush()
    return {}, {}

  bucket = drafter.launch_draft(ds_seqs)

  limits = [max_draft_len(seq, budget) for seq in ds_seqs]
  eligible, l_sessions, next_ids = [], [], []
  for i, (seq, lim) in enumerate(zip(ds_seqs, limits)):
    sess = sessions[seq.id]
    if lim + 1 >= s.min_copy and sess.t >= s.min_copy:
      eligible.append((i, sess, lim))
      l_sessions.append(sess.l_sess)
      next_ids.append(seq.tokens[-1])

  tops = (
    mix.start.locate_batch(l_sessions, next_ids, mx.top_k) if eligible else []
  )
  r_sessions, r_starts, r_maxs, r_meta = [], [], [], []
  for (i, sess, lim), top in zip(eligible, tops):
    for l_pos, l_score in top:
      if sess.t - l_pos < s.min_copy:
        continue
      r_sessions.append(sess.r_sess)
      r_starts.append(l_pos)
      r_maxs.append(lim)
      r_meta.append((i, l_pos + 1, l_score))

  groups = {}
  if r_sessions:
    stop_th = mx.stop_by_batch[min(len(list_seq), len(mx.stop_by_batch)) - 1]
    scan = mix.end.locate_batch(
      r_sessions, r_starts, r_maxs, return_stats=True, threshold=stop_th,
    )
    for (i, start, score), sess, end, rmax, rmean, stop in zip(
      r_meta, r_sessions, *scan,
    ):
      n = end - start
      if n <= 0 or n + 1 < s.min_copy:
        continue
      item = (start, n, score, rmax, rmean)
      if mix.router.m6:
        src, cap = end == sess.t, n == limits[i]
        item += (not (src or cap), src, cap, stop)
      groups.setdefault(i, []).append(item)

  drafts, pre_probs, options = drafter.route(bucket, ds_seqs, groups)
  picks, lens, dual = _select_mix(
    scheduler, pre_probs, limits, options, len(list_seq), budget,
  )
  extras, pairs = {}, {}
  for i, (seq, draft, n) in enumerate(zip(ds_seqs, drafts, lens)):
    if i in picks:
      start, length, _, _, _ = picks[i]
      extras[seq.id] = seq.tokens[start:start + length]
      if i in dual:
        # Copy owns the real row even when DSpark was the primary.
        del draft[dual[i]:]
        pairs[seq.id] = (draft, bool(n))
    elif n:
      del draft[n:]
      extras[seq.id] = draft
  return extras, pairs
