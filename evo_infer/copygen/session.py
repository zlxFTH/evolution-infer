import math

import torch

from .matcher import SuffixMatcher

class CopyGenSession:
  def __init__(self, heads, prompt_ids):
    self.heads       = heads
    self.prompt_len  = len(prompt_ids)
    self.matcher     = SuffixMatcher(prompt_ids)
    self.t           = 0
    self.last_hidden = None

  def commit(self, ids, hidden):
    start = self.t
    for tok in ids[max(0, self.prompt_len - start) :]:
      self.matcher.append(tok)
    self.t          += len(ids)
    self.last_hidden = hidden

  @torch.no_grad()
  def propose(self, next_id, budget):
    cfg      = self.heads.params.copygen
    min_copy = self.heads.params.spec.min_copy
    matcher  = self.matcher
    if matcher.longest < cfg.min_match or budget < min_copy:
      return []
    starts = [
      s for s in matcher.candidates(cfg.max_candidates)
      if matcher.tokens[s] == next_id and len(matcher.tokens) - s >= min_copy
    ]
    if not starts:
      return []
    feat = self.heads.features(self.last_hidden, matcher.longest)
    prob = torch.softmax(self.heads.trigger_head(feat).float(), -1)[..., 1]
    if prob.item() < cfg.trigger_threshold:
      return []
    log_len = self.heads.log_length(feat).item()
    length  = (
      budget if log_len >= math.log(budget)
      else max(1, math.floor(math.exp(log_len)))
    )
    if length < min_copy:
      return []
    start = starts[0]
    return matcher.tokens[start : start + min(length, budget)]
