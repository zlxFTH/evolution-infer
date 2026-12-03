import torch

from ..training import Anchors, candidate_batch, two_stage_end_losses

def _start_nll(logits, positive):
  valid = positive.any(1)
  logits, positive = logits[valid], positive[valid]
  numerator = logits.masked_fill(~positive, -torch.inf).logsumexp(1)
  return (logits.logsumexp(1) - numerator).sum()

def loss(locator, x, tokens, prompt_len, anchors, *, q=None, candidates=None):
  batch = Anchors(x, anchors)
  if candidates is None:
    candidates = candidate_batch(
      x, tokens, prompt_len, anchors, locator.min_copy,
    )
  positions, overlaps, lengths = candidates
  matches = lengths == (batch.right - batch.left)[:, None]
  copy = batch.positive[:, None]
  pos_cands = matches & copy
  has_match = pos_cands.any(1)
  force = torch.where(has_match, pos_cands.to(torch.long).argmax(1), -1)
  coarse, fine = locator.forward_start(
    x, batch.visible, positions, overlaps, q=q, force_include=force,
  )
  positive = torch.cat((~copy, pos_cands), dim=1)
  q_pos = q[batch.positive] if q is not None else None
  return {
    "coarse": _start_nll(coarse, positive),
    "start": _start_nll(fine, positive),
    **two_stage_end_losses(locator, x, batch, q=q_pos),
  }
