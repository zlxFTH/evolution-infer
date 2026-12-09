import torch
import torch.nn.functional as F

SCAN_CHUNK = 64
MAX_TRAIN_LEN = 2048
EARLY_STOP_EPS = 1e-3

class HazardRSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.t = 0
    self.last_q = None
    weight = model.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.numel()))

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.t
    end = start + len(ids)
    x = self.model(hidden)
    q = self.model.encode_query([h[-1:] for h in hidden])
    self.x[start:end] = x
    self.t = end
    self.last_q = q

  @torch.no_grad()
  def locate(self, l):
    return self.model.locate(self.x[:self.t], l, self.last_q)

def hazard_loss(logits, t, l, right, min_copy, m):
  offs = torch.arange(logits.size(1), device=logits.device)[None, :]
  length = right - l
  in_range = (offs >= min_copy) & (offs <= m[:, None])
  cont_mask = in_range & (offs < length[:, None])
  stop_mask = (
    in_range & (offs == length[:, None]) & (right < t)[:, None]
  )
  mask = cont_mask | stop_mask
  targets = stop_mask.to(logits.dtype)
  bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
  return bce.masked_fill(~mask, 0).sum()

def hazard_predict(scores, l, min_copy, end_cost_ratio):
  s = scores.float()
  m = len(s) - 1
  cont = F.logsigmoid(-s)
  cont[:min_copy] = 0.0
  log_surv = cont[:-1].cumsum(0)
  lengths = torch.arange(1, m + 1, device=s.device)
  if end_cost_ratio is None or end_cost_ratio <= 0:
    score = log_surv + F.logsigmoid(s[1:])
    score[-1] = log_surv[-1]
  else:
    exp_acc = 1 + log_surv.exp().cumsum(0)
    score = exp_acc / (1 + end_cost_ratio * lengths)
  return int(l) + min_copy + score[min_copy - 1:].argmax().item()

def chunk_survival(scores, start, min_copy):
  skip = max(0, min_copy - start)
  if skip >= scores.numel():
    return 0.0
  return F.logsigmoid(-scores[skip:].float()).sum().item()
