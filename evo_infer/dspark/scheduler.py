import math

class Scheduler:
  def __init__(self, params):
    self.params = params

  def schedule(self, probs, max_lens):
    pre_probs = probs.float().cumprod(dim=1).tolist()
    cands = [
      (p, b)
      for b, (row, lim) in enumerate(zip(pre_probs, max_lens))
      for p in row[: lim]
    ]
    cands.sort(reverse=True)
    n = len(max_lens)

    sp       = self.params.spec
    cost_r   = sp.verify_cost
    undo_c   = sp.undo_cost
    best_k   = 0
    best_tps = n / (1.0 + cost_r * n)
    expected = float(n)
    cur_surv = [1.0] * n

    for k, (p, b) in enumerate(cands, start=1):
      expected += p
      cur_surv[b] = p
      undo = undo_c * (1.0 - math.prod(cur_surv))
      tps = expected / (1.0 + cost_r * (n + k) + undo)
      if tps > best_tps:
        best_k, best_tps = k, tps

    lens = [0] * n
    for _, b in cands[: best_k]:
      lens[b] += 1
    return lens
