from ..training import Anchors, candidate_batch, ce, two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors):
  batch = Anchors(x, anchors)
  positions, overlaps, _ = candidate_batch(
    x, tokens, prompt_len, anchors, locator.min_copy,
  )
  logits = locator.start_logits(x, batch.visible, positions, overlaps)
  target = (positions == batch.left[:, None]).long().argmax(1) + 1
  target = target.masked_fill(~batch.positive, 0)
  start = ce(logits, target)
  return {"start": start, **two_stage_end_losses(locator, x, batch)}
