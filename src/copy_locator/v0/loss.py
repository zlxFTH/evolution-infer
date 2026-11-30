from ..training import Anchors, candidate_batch, ce

def loss(locator, x, tokens, prompt_len, anchors):
  batch = Anchors(x, anchors)
  positions, overlaps, _ = candidate_batch(
    x, tokens, prompt_len, anchors, locator.min_copy, None, dense=True,
  )
  logits = locator.start_logits(x, batch.visible, positions, overlaps)
  start = ce(logits, batch.left + 1)
  visible, left, right = batch.ends()
  end = ce(locator.end_logits(x, visible, left), right - 1) if len(left) else (
    x.new_zeros(())
  )
  return {"start": start, "end": end}
