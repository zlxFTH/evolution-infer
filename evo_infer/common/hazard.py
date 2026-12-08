import torch
import torch.nn.functional as F

DEFAULT_MAX_SCAN = 512
SCAN_CHUNK = 64
MAX_TRAIN_LEN = 2048
EARLY_STOP_EPS = 1e-3

class HazardRSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.visible = 0
    self.last_q = None
    weight = model.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.numel()))

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.visible
    end = start + len(ids)
    x = self.model(hidden)
    q = self.model.encode_query([h[-1:] for h in hidden])
    self.x[start:end] = x
    self.visible = end
    self.last_q = q[-1:]

  @torch.no_grad()
  def locate(self, left):
    v = self.visible
    return self.model.locate(self.x[:v], left, None, self.last_q, None)

def slice_source(x, visible, left, m, x_eos):
  visible = torch.as_tensor(visible, device=x.device)
  pos = left + torch.arange(m + 1, device=x.device)
  safe = pos.minimum(visible - 1).clamp_min(0)
  src = x[safe]
  eos = x_eos.to(x.dtype)
  return torch.where((pos == visible)[..., None], eos, src)

def build_causal_batch(x, visible, left, m, q, x_eos):
  m_max = int(m.max().item())
  offs = torch.arange(m_max + 1, device=x.device)
  pos = left[:, None] + offs[None, :]
  tok_valid = offs[None, :] <= m[:, None]
  is_eos = tok_valid & (pos == visible[:, None])
  safe = pos.minimum(visible[:, None] - 1).clamp_min(0)
  src = x[safe]
  src = torch.where(is_eos[..., None], x_eos.to(x.dtype), src)
  src = src.masked_fill(~tok_valid[..., None], 0)
  return torch.cat((q.to(x.dtype)[:, None], src), dim=1)

def hazard_loss(logits, visible, left, right, min_copy, m):
  offs = torch.arange(logits.size(1), device=logits.device)[None, :]
  length = right - left
  in_range = (offs >= min_copy) & (offs <= m[:, None])
  cont_mask = in_range & (offs < length[:, None])
  stop_mask = (
    in_range & (offs == length[:, None]) & (right < visible)[:, None]
  )
  mask = cont_mask | stop_mask
  targets = stop_mask.to(logits.dtype)
  bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
  return bce.masked_fill(~mask, 0).sum()

def hazard_predict(logits, left, m, min_copy, end_cost_ratio):
  m_max = logits.size(1) - 1
  dtype = torch.promote_types(logits.dtype, torch.float32)
  offs = torch.arange(logits.size(1), device=logits.device)[None, :]
  cont = F.logsigmoid(-logits.to(dtype)).masked_fill(offs < min_copy, 0.0)
  log_surv = cont[:, :-1].cumsum(1)
  lengths = torch.arange(1, m_max + 1, device=logits.device)[None, :]
  inside = lengths <= m[:, None]
  valid = inside & (lengths >= min_copy)
  if end_cost_ratio is None or end_cost_ratio <= 0:
    log_h = F.logsigmoid(logits[:, 1:].to(dtype))
    log_p = log_surv + torch.where(lengths == m[:, None], 0.0, log_h)
    return left + log_p.masked_fill(~valid, -torch.inf).argmax(dim=1) + 1
  surv = log_surv.exp().masked_fill(~inside, 0.0)
  exp_acc = 1 + surv.cumsum(1)
  cost = 1 + end_cost_ratio * lengths.to(dtype)
  utility = (exp_acc / cost).masked_fill(~valid, -torch.inf)
  return left + utility.argmax(dim=1) + 1

def chunk_survival(logits, start_k, min_copy):
  offs = torch.arange(
    start_k, start_k + logits.size(1), device=logits.device,
  )
  keep = offs >= min_copy
  terms = F.logsigmoid(-logits.to(torch.float32))
  return float(terms.masked_fill(~keep[None, :], 0.0).sum())
