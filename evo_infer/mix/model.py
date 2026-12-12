import math

import torch
import torch.nn.functional as F
from torch import nn

from ..dspark import DraftState, DSparkModel
from ..l_locator import LLocator
from ..r_locator import RLocator

MixDraft = DSparkModel
MixStart = LLocator

def chunk_survival(scores, start, min_copy):
  skip = max(0, min_copy - start)
  if skip >= scores.numel():
    return 0.0
  return F.logsigmoid(-scores[skip :].float()).sum().item()

class MixEnd(RLocator):
  @torch.inference_mode()
  def locate_utility(self, x, l, q, p_copy, agree, max_draft_len):
    s, mx    = self.params.spec, self.params.mix
    t        = len(x)
    span_cap = min(t - l, max_draft_len + 1)
    if span_cap < s.min_copy:
      return 0, -math.inf
    src = x[l : l + span_cap]
    _, conv, recur = self.gdn.forward_seq(q, None, None)
    logits, log_surv, start = [], 0.0, 0
    while start < len(src):
      end = min(start + mx.scan_chunk, len(src))
      feat, conv, recur = self.gdn.forward_seq(src[start : end], conv, recur)
      scores = self._score(feat, q)
      logits.append(scores)
      log_surv += chunk_survival(scores, start, s.min_copy)
      start   = end
      scanned = start - 1
      if start > s.min_copy and scanned > 0:
        tail = 1.0 if agree is None else float(agree[scanned - 1])
        if tail < mx.branch_threshold:
          break
        if (
          mx.early_stop_eps > 0
          and p_copy * math.exp(log_surv) * tail < mx.early_stop_eps
        ):
          break
    n_extra = start - 1
    if n_extra < s.min_copy - 1:
      return 0, -math.inf
    all_logits = torch.cat(logits, dim=0).float()
    offs       = torch.arange(all_logits.numel(), device=x.device)
    cont       = F.logsigmoid(-all_logits).masked_fill(offs < s.min_copy, 0.0)
    r_surv     = cont.cumsum(0)[1 : n_extra + 1].exp()
    ag         = (
      torch.ones(n_extra, device=x.device, dtype=torch.float32)
      if agree is None
      else agree[: n_extra].to(device=x.device, dtype=torch.float32)
    )
    tok_surv    = p_copy * r_surv * ag
    d_idx       = torch.arange(1, n_extra + 1, device=x.device)
    branch_ok   = (ag >= mx.branch_threshold).cumprod(0).bool()
    valid       = (d_idx >= s.min_copy - 1) & branch_ok
    exp_emitted = 1.0 + tok_surv.cumsum(0)
    cost        = (
      1.0 + mx.end_cost_ratio * d_idx.float()
      + mx.replay_cost * (1.0 - tok_surv)
    )
    utility   = (exp_emitted / cost).masked_fill(~valid, -math.inf)
    best_idx  = int(utility.argmax().item())
    best_util = float(utility[best_idx].item())
    if not math.isfinite(best_util):
      return 0, -math.inf
    return best_idx + 1, best_util

class Mix(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    self.draft  = MixDraft(self.params)
    self.start  = MixStart(self.params)
    self.end    = MixEnd(self.params)

  def load_components(self, dspark, start, end):
    pairs = ((self.draft, dspark), (self.start, start), (self.end, end))
    for mod, src in pairs:
      if src is not None:
        state = src.state_dict() if isinstance(src, nn.Module) else src
        mod.load_state_dict(state)
    return self
