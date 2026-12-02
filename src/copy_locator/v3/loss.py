from ..training import Anchors, candidate_batch, two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors, *, candidates=None):
  batch = Anchors(x, anchors)
  if candidates is None:
    candidates = candidate_batch(
      x, tokens, prompt_len, anchors, locator.min_copy,
    )
  positions, overlaps, lengths = candidates
  logits = locator.start_logits(x, batch.visible, positions, overlaps)
  weights = lengths.masked_fill(lengths < locator.min_copy, 0).to(x.dtype)
  weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
  log_probs = logits.log_softmax(1)
  candidate_lp = log_probs[:, 1:].masked_fill(weights == 0, 0)
  start = -(weights * candidate_lp).sum()
  start = start - log_probs[~batch.positive, 0].sum()
  return {"start": start, **two_stage_end_losses(locator, x, batch)}
