import torch
import torch.nn.functional as F

from ..training import Anchors, candidate_batch, two_stage_end_losses

def _balanced_bce(logits, pos_mask, valid_mask, is_pos):
  losses = []
  for b in range(logits.size(0)):
    v = valid_mask[b]
    if not v.any():
      continue
    s = logits[b, v]
    if is_pos[b]:
      p = pos_mask[b, v]
      if p.any():
        losses.append(F.binary_cross_entropy_with_logits(
          s[p], torch.ones_like(s[p]),
        ))
      if (~p).any():
        neg = s[~p]
        if neg.numel() > 16:
          neg = neg.topk(16).values
        losses.append(F.binary_cross_entropy_with_logits(
          neg, torch.zeros_like(neg),
        ))
    else:
      hard = s.topk(min(16, s.numel())).values
      losses.append(F.binary_cross_entropy_with_logits(
        hard, torch.zeros_like(hard),
      ))
  return torch.stack(losses).sum() if losses else logits.new_zeros(())

def loss(locator, x, tokens, prompt_len, anchors, *, q=None, candidates=None):
  batch = Anchors(x, anchors)
  if candidates is None:
    candidates = candidate_batch(
      x, tokens, prompt_len, anchors, locator.min_copy,
    )
  positions, overlaps, lengths = candidates
  valid = (
    (positions >= 0) & (positions <= batch.visible[:, None] - locator.min_copy)
  )
  matches = lengths == (batch.right - batch.left)[:, None]
  pos_cands = matches & batch.positive[:, None]
  has_match = pos_cands.any(1)
  force = torch.where(has_match, pos_cands.to(torch.long).argmax(1), -1)
  coarse, fine = locator.forward_start(
    x, batch.visible, positions, overlaps, q=q, force_include=force,
  )
  coarse_valid = valid & (~batch.positive[:, None] | has_match[:, None])
  fine_valid = coarse_valid & torch.isfinite(fine)
  q_pos = q[batch.positive] if q is not None else None
  return {
    "coarse": _balanced_bce(coarse, pos_cands, coarse_valid, batch.positive),
    "start": _balanced_bce(fine, pos_cands, fine_valid, batch.positive),
    **two_stage_end_losses(locator, x, batch, q=q_pos),
  }
