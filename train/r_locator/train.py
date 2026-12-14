from ..utils.data import conversation_spans, copy_positions
from ..utils.locator import backward_chunks

R_LABEL_BATCH_SIZE = 16

def r_labels(row, min_copy):
  tokens, _, copy_segs = conversation_spans(row)
  return tokens, list(copy_positions(copy_segs, min_copy))

def make_r_item(min_copy):
  def build(row, _rng):
    tokens, labels = r_labels(row, min_copy)
    return {"tokens": tokens, "labels": labels} if labels else None

  return build

def backward_r(locator, x, labels, num_pos, batch_size, q):
  return backward_chunks(
    x, q, labels, num_pos, batch_size,
    lambda f, y, qc, _: {"end": locator.loss(f, y, qc)},
  )
