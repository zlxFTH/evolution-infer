def mix_totals(batch, actions):
  used = 0
  accepted = float(batch)
  failed = 0.0
  clean = 1.0
  for n, e, f in actions:
    used += n
    accepted += e
    failed += 1.0 - f
    clean *= f
  return used, accepted, failed, clean

class Scheduler:
  def __init__(self, params):
    self.params = params

  def mix_rate(self, used, accepted, failed, clean, overhead=0.0):
    s = self.params.spec
    cost = (
      1.0 + overhead + s.eager_cost * (used > 0)
      + s.verify_cost * used
      + s.r_act * (1.0 - clean)
      + s.r_marg * failed
    )
    return accepted / cost

  def schedule_mix(self, probs, limits, batch, budget, copies):
    used, accepted, failed, clean = mix_totals(batch, copies.values())
    cap = budget - used
    lens = [0] * len(probs)
    if cap <= 0:
      return lens

    cands = [
      (p, i)
      for i, (row, lim) in enumerate(zip(probs, limits))
      if i not in copies
      for p in row[:lim]
      if p > 0
    ]
    cands.sort(key=lambda item: item[0], reverse=True)

    best = self.mix_rate(used, accepted, failed, clean)
    best_k = 0
    surv = [1.0] * len(probs)
    for k, (p, i) in enumerate(cands, 1):
      if k > cap:
        break
      accepted += p
      failed += surv[i] - p
      clean *= p / surv[i]
      surv[i] = p
      rate = self.mix_rate(used + k, accepted, failed, clean)
      if rate > best:
        best, best_k = rate, k

    for j in range(best_k):
      lens[cands[j][1]] += 1
    return lens

  def schedule(self, probs, max_lens, already_eager=False, used_draft=0):
    if isinstance(probs, list):
      pre_probs = probs
    else:
      pre_probs = probs.float().cumprod(dim=1).tolist()
    cands = [
      (p, b)
      for b, (row, lim) in enumerate(zip(pre_probs, max_lens))
      for p in row[: lim]
    ]
    cands.sort(key=lambda item: item[0], reverse=True)
    n = len(max_lens)

    s         = self.params.spec
    cap       = max(0, s.max_batch_draft - used_draft)
    eager_pen = 0.0 if already_eager else s.eager_cost
    best_k    = 0
    best_tps  = float(n)
    expected  = float(n)
    cur_surv  = [1.0] * n
    fail_sum  = 0.0

    for k, (p, b) in enumerate(cands, start=1):
      if s.max_batch_draft > 0 and k > cap:
        break
      expected   += p
      fail_sum   += cur_surv[b] - p
      cur_surv[b] = p
      cost = (
        1.0 + eager_pen + s.verify_cost * k + s.undo_cost * fail_sum
      )
      tps  = expected / cost
      if tps > best_tps:
        best_k, best_tps = k, tps

    lens = [0] * n
    for _, b in cands[: best_k]:
      lens[b] += 1
    return lens
