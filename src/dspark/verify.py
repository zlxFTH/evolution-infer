import torch
from torch import Tensor

from infer.decode.sampling import SamplingParams

def verify_draft(
  target_logits: Tensor, draft_tokens: list[int], sampling: SamplingParams,
  draft_probs: list[Tensor] | None = None,
) -> tuple[list[int], int]:
  length = len(draft_tokens)
  if sampling.temperature <= 0:
    picks = target_logits[:length + 1].argmax(dim=-1).tolist()
    for i, token in enumerate(draft_tokens):
      if token != picks[i]:
        return picks[:i + 1], i
    return picks, length

  for i, token in enumerate(draft_tokens):
    p, q = sampling.probs(target_logits[i]), draft_probs[i]
    accept = (p[token] / q[token]).clamp(max=1)
    if torch.rand((), device=p.device, generator=sampling.generator) >= accept:
      residual = (p - q).clamp_min_(0)
      correction = torch.multinomial(residual, 1, generator=sampling.generator)
      return draft_tokens[:i] + [correction.item()], i
  return draft_tokens + [sampling.sample(target_logits[length])], length
