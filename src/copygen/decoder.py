import math
from collections import deque

import torch

from spec_decode import generate_with_copy
from .matcher import MIN_COPY, MIN_MATCH, SuffixMatcher

@torch.inference_mode()
def generate_copygen(
  model, cache, heads, prompt_ids, max_new_tokens, eos_token_id=None,
  *, cot_end_ids=(), trigger_threshold=0.5, temperature=0.0, top_k=0, top_p=1.0,
  generator=None, stats=None,
):
  ctx_ids = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
  sampling = dict(temperature=temperature, top_k=top_k, top_p=top_p, generator=generator)
  if heads is None:
    return generate_with_copy(model, cache, ctx_ids, max_new_tokens, eos_token_id, stats=stats, **sampling)

  cot_end_ids = (cot_end_ids,) if isinstance(cot_end_ids, int) else tuple(cot_end_ids)
  tail = deque(maxlen=len(cot_end_ids))
  stage = 1 if cot_end_ids else 2
  matcher = SuffixMatcher(ctx_ids, seg=0)
  pos = len(ctx_ids)

  def propose(history, hidden, next_id, budget):
    nonlocal pos, stage
    for tok in history[pos:]:
      matcher.append(tok, stage)
      if stage == 1:
        tail.append(tok)
        if tuple(tail) == cot_end_ids:
          stage = 2
    pos = len(history)

    if matcher.longest < MIN_MATCH:
      return []
    starts = [s for s in matcher.candidates() if matcher.tokens[s] == next_id]
    if not starts:
      starts = matcher.fallback(next_id)
    if not starts:
      return []

    feat = heads.features(hidden[-1], matcher.longest)
    if torch.softmax(heads.trigger_head(feat).float(), dim=-1)[..., 1].item() < trigger_threshold:
      return []

    log_len = heads.log_length(feat).item()
    prop_len = budget if log_len >= math.log(budget) else max(1, math.floor(math.exp(log_len)))
    return [matcher.slice_draft(s, min(prop_len, budget)) for s in starts]

  return generate_with_copy(
    model, cache, ctx_ids, max_new_tokens, eos_token_id,
    propose=propose, min_copy_len=MIN_COPY, stats=stats, **sampling,
  )
