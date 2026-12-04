def verify_draft(
  target_logits, draft_tokens,
):
  length = len(draft_tokens)
  picks = target_logits[:length + 1].argmax(dim=-1).tolist()
  for i, token in enumerate(draft_tokens):
    if token != picks[i]:
      return picks[:i + 1], i
  return picks, length
