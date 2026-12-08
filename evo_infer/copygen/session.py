import math
from collections import deque

import torch

from .matcher import MAX_CANDIDATES, MIN_COPY, MIN_MATCH, SuffixMatcher

class CopyGenSession:
  min_copy = MIN_COPY

  def __init__(self, heads, prompt_ids, cot_end_ids, trigger_threshold):
    self.heads = heads
    self.prompt_len = len(prompt_ids)
    self.matcher = SuffixMatcher(prompt_ids, 0)
    self.ends = (
      (cot_end_ids,) if isinstance(cot_end_ids, int) else tuple(cot_end_ids)
    )
    self.tail = deque(maxlen=len(self.ends))
    self.stage = 1 if self.ends else 2
    self.threshold = trigger_threshold
    self.visible = 0
    self.last_hidden = None

  def commit(self, ids, hidden):
    start = self.visible
    for tok in ids[max(0, self.prompt_len - start):]:
      self.matcher.append(tok, self.stage)
      if self.stage == 1:
        self.tail.append(tok)
        if tuple(self.tail) == self.ends:
          self.stage = 2
    self.visible += len(ids)
    self.last_hidden = hidden

  def propose(self, history, next_id, budget):
    matcher = self.matcher
    if matcher.longest < MIN_MATCH:
      return []
    starts = [
      s for s in matcher.candidates(MAX_CANDIDATES)
      if matcher.tokens[s] == next_id
    ]
    if not starts:
      starts = matcher.fallback(next_id, MAX_CANDIDATES)
    if not starts:
      return []
    feat = self.heads.features(self.last_hidden, matcher.longest)
    prob = torch.softmax(self.heads.trigger_head(feat).float(), -1)[..., 1]
    if prob.item() < self.threshold:
      return []
    log_len = self.heads.log_length(feat).item()
    length = budget if log_len >= math.log(budget) else max(
      1, math.floor(math.exp(log_len)),
    )
    return matcher.slice_draft(starts[0], min(length, budget))
