from ..common import MAX_CANDIDATES
from ..training import Anchors, IGNORE_TARGET, candidate_batch, ce
from ..training import two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors):
  batch = Anchors(x, anchors)
  positions, overlaps, lengths = candidate_batch(
    x, tokens, prompt_len, anchors, locator.min_copy, MAX_CANDIDATES,
  )
  logits = locator.start_logits(x, batch.visible, positions, overlaps)
  matches = (lengths == (batch.right - batch.left)[:, None])
  target = matches.long().argmax(1) + 1
  target = target.masked_fill(~matches.any(1), IGNORE_TARGET)
  target = target.masked_fill(~batch.positive, 0)
  start = ce(logits, target)
  return {"start": start, **two_stage_end_losses(locator, x, batch)}
