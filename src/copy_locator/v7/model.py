from ..common import CandidateStart
from ..v6.model import CopyLocator as V6CopyLocator

class CopyLocator(V6CopyLocator):
  start_threshold = 0.

  def choose_start(self, logits, overlaps, *, min_start_prob=None):
    return CandidateStart.choose_start(
      self, logits, overlaps, min_start_prob=min_start_prob,
    )
