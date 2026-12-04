from torch import Tensor

def verify_draft(
  target_logits: Tensor, draft_tokens: list[int],
) -> tuple[list[int], int]:
  """Return emitted tokens and the number of accepted draft tokens."""
  length = len(draft_tokens)
  picks = target_logits[:length + 1].argmax(dim=-1).tolist()
  for i, token in enumerate(draft_tokens):
    if token != picks[i]:
      return picks[:i + 1], i
  return picks, length
