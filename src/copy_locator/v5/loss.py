import torch

from ..training import Anchors, candidate_batch, two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors, *, q=None, candidates=None):
  batch = Anchors(x, anchors)
  if candidates is None:
    candidates = candidate_batch(
      x, tokens, prompt_len, anchors, locator.min_copy,
    )
  positions, overlaps, lengths = candidates
  logits = locator.start_logits(x, batch.visible, positions, overlaps, q=q)
  matches = lengths == (batch.right - batch.left)[:, None]
  copy = batch.positive[:, None]
  positive = torch.cat((~copy, matches & copy), dim=1)
  # Exclude rows with no target before reducing their masked logits.
  valid_rows = positive.any(1)
  logits, positive = logits[valid_rows], positive[valid_rows]
  numerator = logits.masked_fill(~positive, -torch.inf).logsumexp(1)
  start = (logits.logsumexp(1) - numerator).sum()
  # The teacher-forced block/token CEs are the joint NLL, before top-k search.
  q_pos = q[batch.positive] if q is not None else None
  return {"start": start, **two_stage_end_losses(locator, x, batch, q=q_pos)}
