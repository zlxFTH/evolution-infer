import math

import torch
import torch.nn.functional as F
from torch import nn

from ..dspark import DSparkModel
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
  def locate_utility(
    self, x, l, q, p_copy, agree, verify_probs, max_draft_len,
  ):
    s, mx    = self.params.spec, self.params.mix
    t        = len(x)
    span_cap = min(t - l, max_draft_len + 1)
    if span_cap < s.min_copy:
      return 0, -math.inf

    v_surv = (
      None if verify_probs is None or not verify_probs.numel()
      else verify_probs.to(device=x.device, dtype=torch.float32).cumprod(0)
    )
    if v_surv is not None:
      if (
        mx.early_stop_eps > 0
        and float(v_surv[-1].item()) < mx.early_stop_eps
      ):
        span_cap = min(span_cap, v_surv.numel() + 1)
        if span_cap < s.min_copy:
          return 0, -math.inf
      if span_cap - 1 <= v_surv.numel():
        n_extra   = span_cap - 1
        base_surv = v_surv[: n_extra]
      else:
        base_surv = self._scan_with_prefix(x, l, q, span_cap, agree, v_surv)
        n_extra   = base_surv.numel()
    else:
      base_surv = self._scan_only(x, l, q, span_cap, p_copy, agree)
      n_extra   = base_surv.numel()

    if n_extra < s.min_copy - 1:
      return 0, -math.inf
    ag = (
      torch.ones(n_extra, device=x.device, dtype=torch.float32)
      if agree is None
      else agree[: n_extra].to(device=x.device, dtype=torch.float32)
    )
    tok_surv    = base_surv * ag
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

  def _scan_only(self, x, l, q, span_cap, p_copy, agree):
    s, mx = self.params.spec, self.params.mix
    src   = x[l : l + span_cap]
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
      return x.new_empty(0, dtype=torch.float32)
    all_logits = torch.cat(logits, dim=0).float()
    offs       = torch.arange(all_logits.numel(), device=x.device)
    cont       = F.logsigmoid(-all_logits).masked_fill(offs < s.min_copy, 0.0)
    return p_copy * cont.cumsum(0)[1 : n_extra + 1].exp()

  def _scan_with_prefix(self, x, l, q, span_cap, agree, v_surv):
    s, mx = self.params.spec, self.params.mix
    w     = v_surv.numel()
    v_end = float(v_surv[-1].item())
    src   = x[l : l + span_cap]
    _, conv, recur = self.gdn.forward_seq(q, None, None)
    logits, tail_log, start = [], 0.0, 0
    while start < len(src):
      end = min(start + mx.scan_chunk, len(src))
      feat, conv, recur = self.gdn.forward_seq(src[start : end], conv, recur)
      scores = self._score(feat, q)
      logits.append(scores)
      tail_log += chunk_survival(scores, start, max(s.min_copy, w + 1))
      start   = end
      scanned = start - 1
      if scanned > w:
        tail = 1.0 if agree is None else float(agree[scanned - 1])
        if tail < mx.branch_threshold:
          break
        if (
          mx.early_stop_eps > 0
          and v_end * math.exp(tail_log) * tail < mx.early_stop_eps
        ):
          break
    n_extra = start - 1
    if n_extra <= w:
      return v_surv[: n_extra]
    all_logits = torch.cat(logits, dim=0).float()
    offs       = torch.arange(all_logits.numel(), device=x.device)
    cont       = F.logsigmoid(-all_logits).masked_fill(offs < s.min_copy, 0.0)
    tail_surv  = v_surv[-1] * cont[w + 1 : n_extra + 1].cumsum(0).exp()
    return torch.cat((v_surv, tail_surv), dim=0)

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
