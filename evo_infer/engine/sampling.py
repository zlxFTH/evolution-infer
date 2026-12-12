import torch

def _softmax_temp(logits, temperature):
  x = logits.float()
  shifted = (x - x.amax(dim=-1, keepdim=True)) / temperature
  return shifted.softmax(dim=-1)

def sample_token(logits, temperature):
  if temperature == 0.0:
    return int(logits.argmax(dim=-1).item())
  probs = _softmax_temp(logits, temperature)
  return int(torch.multinomial(probs, 1).item())

def sample_tokens(logits, temperature):
  if temperature == 0.0:
    return logits.argmax(dim=-1), None
  probs = _softmax_temp(logits, temperature)
  return torch.multinomial(probs, 1).squeeze(-1), probs

def verify_greedy(picks, draft_tokens):
  for i, token in enumerate(draft_tokens):
    if token != picks[i]:
      return picks[:i + 1], i
  return picks[:len(draft_tokens) + 1], len(draft_tokens)

def verify_draft(target_logits, draft_tokens, draft_probs, temperature):
  length = len(draft_tokens)
  if temperature == 0.0:
    picks = target_logits[:length + 1].argmax(dim=-1).tolist()
    return verify_greedy(picks, draft_tokens)

  p_all = _softmax_temp(target_logits[:length + 1], temperature)
  if length == 0:
    return [int(torch.multinomial(p_all[0], 1).item())], 0

  idx = torch.tensor(draft_tokens, dtype=torch.long, device=p_all.device)
  p_toks = p_all[:length].gather(1, idx[:, None]).squeeze(1)
  if draft_probs is None:
    ratios = p_toks
  else:
    q_toks = draft_probs[:length].gather(1, idx[:, None]).squeeze(1)
    ratios = (p_toks / q_toks.clamp_min(1e-12)).clamp_max(1.0)
  accepts = (torch.rand(length, device=p_all.device) < ratios).tolist()

  for i, ok in enumerate(accepts):
    if ok:
      continue
    if draft_probs is None:
      residual = p_all[i].clone()
      residual[draft_tokens[i]] = 0.0
    else:
      residual = (p_all[i] - draft_probs[i]).clamp_min_(0.0)
    total = residual.sum()
    dist = residual / total if total > 0.0 else p_all[i]
    correction = int(torch.multinomial(dist, 1).item())
    return list(draft_tokens[:i]) + [correction], i

  bonus = int(torch.multinomial(p_all[length], 1).item())
  return list(draft_tokens) + [bonus], length
