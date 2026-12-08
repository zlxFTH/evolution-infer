DEFAULT_VERIFY_COST_RATIO = 0.05

class ConfidenceScheduler:
  def __init__(self, verify_cost_ratio, latency_table):
    self.verify_cost_ratio = verify_cost_ratio
    self.latency_table = latency_table

  def _cost(self, total_tokens):
    if self.latency_table is not None:
      idx = min(total_tokens, len(self.latency_table) - 1)
      return self.latency_table[idx]
    return 1.0 + self.verify_cost_ratio * total_tokens

  def schedule(self, conf_probs, max_lens):
    survival = conf_probs.float().cumprod(dim=1).tolist()
    candidates = [
      (score, b) for b, (row, limit) in enumerate(zip(survival, max_lens))
      for score in row[:max(0, limit)]
    ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    num_reqs = len(max_lens)
    best_k, best_tps = 0, num_reqs / self._cost(num_reqs)
    expected = float(num_reqs)
    for k, (score, _) in enumerate(candidates, start=1):
      expected += score
      tps = expected / self._cost(num_reqs + k)
      if tps > best_tps:
        best_k, best_tps = k, tps
    lengths = [0] * num_reqs
    for _, b in candidates[:best_k]:
      lengths[b] += 1
    return lengths

def verify_draft(target_logits, draft_tokens):
  length = len(draft_tokens)
  picks = target_logits[:length + 1].argmax(dim=-1).tolist()
  for i, token in enumerate(draft_tokens):
    if token != picks[i]:
      return picks[:i + 1], i
  return picks, length
