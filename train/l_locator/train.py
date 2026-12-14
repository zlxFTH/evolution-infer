from bisect import bisect_right
from collections import defaultdict

from evo_infer.utils.index import build_candidates
from ..utils.data import conversation_spans, copy_positions, row_turns
from ..utils.locator import backward_chunks

MAX_POS_PER_ROW    = 48
MIN_NEG_PER_ROW    = 16
L_LABEL_BATCH_SIZE = 16

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def _has_copy(tokens, positions, t, turn_end, min_copy):
  if t + min_copy > turn_end:
    return False
  count = bisect_right(positions, t - min_copy)
  pat   = tokens[t : t + min_copy]
  for pos in positions[: count]:
    if tokens[pos : pos + min_copy] == pat:
      return True
  return False

def l_labels(row, rng, min_copy):
  tokens, spans, copy_segs = conversation_spans(row)
  pos_ts, hard_ts = set(), set()
  for t, l, r in copy_positions(copy_segs, min_copy):
    pos_ts.add(t)
    end = t + (r - l)
    hard_ts.update(range(end - min_copy + 1, end + 1))

  positions = defaultdict(list)
  for pos, tok in enumerate(tokens):
    positions[tok].append(pos)

  pos, hard_pool, ord_pool = [], [], []
  for start, end in spans:
    for t in range(start, end):
      ps = positions[tokens[t]]
      if ps[0] > t - min_copy:
        continue
      if t in pos_ts:
        if _has_copy(tokens, ps, t, end, min_copy):
          pos.append((t, end, 1))
      elif t in hard_ts:
        if not _has_copy(tokens, ps, t, end, min_copy):
          hard_pool.append((t, end, 0))
      else:
        ord_pool.append((t, end))

  if len(pos) > MAX_POS_PER_ROW:
    pos = rng.sample(pos, MAX_POS_PER_ROW)

  num_neg  = max(len(pos), MIN_NEG_PER_ROW)
  num_hard = min(len(hard_pool), num_neg // 2)
  rng.shuffle(hard_pool)
  neg      = hard_pool[: num_hard]

  need = num_neg - len(neg)
  if need > 0 and ord_pool:
    rng.shuffle(ord_pool)
    for t, end in ord_pool:
      if not _has_copy(tokens, positions[tokens[t]], t, end, min_copy):
        neg.append((t, end, 0))
        if len(neg) >= num_neg:
          break

  if len(neg) < num_neg and len(hard_pool) > num_hard:
    neg.extend(hard_pool[num_hard : num_hard + num_neg - len(neg)])

  return tokens, pos + neg

def make_l_item(min_copy, right_window):
  def build(row, rng):
    tokens, labels = l_labels(row, rng, min_copy)
    if not labels:
      return None
    p_len = prompt_length(row)
    cands = build_candidates(tokens, p_len, labels, min_copy, right_window)
    return {"tokens": tokens, "labels": labels, "candidates": cands}

  return build

def backward_l(locator, x, q, labels, candidates, n, batch_size):
  def loss_fn(f, y, qc, sl):
    return locator.loss(f, y, qc, candidates[sl])

  return backward_chunks(x, q, labels, n, batch_size, loss_fn)
