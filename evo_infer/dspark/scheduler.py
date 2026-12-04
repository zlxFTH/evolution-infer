from torch import Tensor

class ConfidenceScheduler:
  def __init__(self, max_verify_tokens: int = 64, min_survival: float = 0.05):
    self.max_verify_tokens = max_verify_tokens
    self.min_survival = min_survival

  def schedule(self, conf_probs: Tensor, max_lens: list[int]) -> list[int]:
    survival = conf_probs.float().cumprod(dim=1).tolist()
    candidates = [
      (score, b) for b, (row, limit) in enumerate(zip(survival, max_lens))
      for score in row[:max(0, limit)] if score >= self.min_survival
    ]
    # Stable sorting keeps earlier positions first when survival scores tie.
    candidates.sort(key=lambda item: item[0], reverse=True)
    lengths = [0] * len(max_lens)
    for _, b in candidates[:self.max_verify_tokens]:
      lengths[b] += 1
    return lengths
