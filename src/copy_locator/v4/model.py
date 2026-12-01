from ..v3.model import CopyLocator as V3CopyLocator

class CopyLocator(V3CopyLocator):
  start_threshold = 0.5

  def choose_start(self, logits, overlaps, *, min_start_prob=None):
    if min_start_prob is None:
      min_start_prob = self.start_threshold
    candidates = logits[1:]
    if not candidates.numel():
      return 0
    copy_prob = candidates.logsumexp(0).sub(logits[0]).sigmoid()
    should_copy = copy_prob >= min_start_prob
    pick = candidates.argmax() + 1
    return pick.masked_fill(~should_copy, 0).item()
