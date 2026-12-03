import torch

from ..training import Anchors, candidate_batch, ce, two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors, *, q=None, candidates=None):
  batch = Anchors(x, anchors)
  if candidates is None:
    candidates = candidate_batch(
      x, tokens, prompt_len, anchors, locator.min_copy,
    )
  positions, overlaps, _ = candidates
  matches = positions == batch.left[:, None]
  has_match = batch.positive & matches.any(1)
  force = torch.where(has_match, matches.to(torch.long).argmax(1), -1)
  coarse, fine = locator.forward_start(
    x, batch.visible, positions, overlaps, q=q, force_include=force,
  )
  target = torch.where(has_match, force + 1, 0)
  valid = ~batch.positive | has_match
  q_pos = q[batch.positive] if q is not None else None
  return {
    "coarse": ce(coarse[valid], target[valid]),
    "start": ce(fine[valid], target[valid]),
    **two_stage_end_losses(locator, x, batch, q=q_pos),
  }
