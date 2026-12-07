class ConfidenceScheduler:
  def __init__(self, max_verify_tokens=64, min_survival=0.05):
    self.max_verify_tokens = max_verify_tokens
    self.min_survival = min_survival

  def schedule(self, conf_probs, max_lens):
    survival = conf_probs.float().cumprod(dim=1).tolist()
    candidates = [
      (score, b) for b, (row, limit) in enumerate(zip(survival, max_lens))
      for score in row[:limit] if score >= self.min_survival
    ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    lengths = [0] * len(max_lens)
    for _, b in candidates[:self.max_verify_tokens]:
      lengths[b] += 1
    return lengths

def verify_draft(target_logits, draft_tokens):
  length = len(draft_tokens)
  picks = target_logits[:length + 1].argmax(dim=-1).tolist()
  for i, token in enumerate(draft_tokens):
    if token != picks[i]:
      return picks[:i + 1], i
  return picks, length
