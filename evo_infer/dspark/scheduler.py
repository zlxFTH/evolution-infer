class Scheduler:
  def __init__(self, params):
    self.params = params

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
    cands.sort(reverse=True)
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
