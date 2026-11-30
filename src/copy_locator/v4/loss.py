import torch

from ..training import Anchors, candidate_batch, two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors):
  batch = Anchors(x, anchors)
  positions, overlaps, lengths = candidate_batch(
    x, tokens, prompt_len, anchors, locator.min_copy, None,
  )
  logits = locator.start_logits(x, batch.visible, positions, overlaps)
  matches = lengths == (batch.right - batch.left)[:, None]
  copy = batch.positive[:, None]
  positive = torch.cat((~copy, matches & copy), dim=1)
  numerator = logits.masked_fill(~positive, -torch.inf).logsumexp(1)
  start = (logits.logsumexp(1) - numerator).sum()
  # The teacher-forced block/token CEs are the joint NLL, before top-k search.
  return {"start": start, **two_stage_end_losses(locator, x, batch)}
