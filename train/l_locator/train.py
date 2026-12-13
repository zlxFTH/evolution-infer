from bisect import bisect_right
from collections import Counter, defaultdict
import random

import torch

from evo_infer.l_locator import LLocator
from evo_infer.params import Model, Params
from evo_infer.utils.index import build_candidates
from ..utils.common import ROOT, SEED
from ..utils.data import LocatorDataset, prepare_splits
from ..utils.features import (
  encode_inputs, gpu_autocast, locator_device, prefetch_items, row_turns,
)
from ..utils.runner import (
  backward_chunks, build_parser, print_val_loss, run_training,
)

MAX_POS_PER_ROW = 48
MIN_NEG_PER_ROW = 16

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
  tokens, turn_ends, is_gen = [], [], []
  pos_ts, hard_ts           = set(), set()

  for turn in row_turns(row):
    t_start = len(tokens)
    for seg, key in enumerate(("prompt", "cot", "output")):
      offset, ids = len(tokens), turn[f"{key}_ids"]
      tokens.extend(ids)
      is_gen.extend([seg > 0] * len(ids))
      if not seg:
        continue
      for i, l, r in turn.get(f"copy_{key}", ()):
        start, size = offset + i, r - l
        if size < min_copy:
          continue
        pos_ts.add(start)
        mid = min(size // 2, size - min_copy)
        if mid > 0:
          pos_ts.add(start + mid)
        hard_ts.add(start + size)
        for k in range(1, min_copy):
          hard_ts.add(start + size - k)
    t_end = len(tokens)
    turn_ends.extend([t_end] * (t_end - t_start))

  positions = defaultdict(list)
  for pos, tok in enumerate(tokens):
    positions[tok].append(pos)

  pos, hard_pool, ord_pool = [], [], []
  for t, tok in enumerate(tokens):
    if not is_gen[t]:
      continue
    ps = positions[tok]
    if not ps or ps[0] > t - min_copy:
      continue
    t_end = turn_ends[t]
    if t in pos_ts:
      if _has_copy(tokens, ps, t, t_end, min_copy):
        pos.append((t, t_end, 1))
    elif t in hard_ts:
      if not _has_copy(tokens, ps, t, t_end, min_copy):
        hard_pool.append((t, t_end, 0))
    else:
      ord_pool.append(t)

  if len(pos) > MAX_POS_PER_ROW:
    pos = rng.sample(pos, MAX_POS_PER_ROW)

  num_neg  = max(len(pos), MIN_NEG_PER_ROW)
  num_hard = min(len(hard_pool), num_neg // 2)
  rng.shuffle(hard_pool)
  neg      = hard_pool[: num_hard]

  need = num_neg - len(neg)
  if need > 0 and ord_pool:
    rng.shuffle(ord_pool)
    for t in ord_pool:
      t_end = turn_ends[t]
      if not _has_copy(tokens, positions[tokens[t]], t, t_end, min_copy):
        neg.append((t, t_end, 0))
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

def LDataset(items, min_copy, right_window, seed=SEED):
  return LocatorDataset(items, make_l_item(min_copy, right_window), seed)

def backward_l(locator, x, q, labels, candidates, n, batch_size):
  def loss_fn(f, y, qc, sl):
    return locator.loss(f, y, qc, candidates[sl])

  return backward_chunks(x, q, labels, n, batch_size, loss_fn)

@torch.no_grad()
def eval_l(locator, validation):
  locator.eval()

  min_copy     = locator.params.spec.min_copy
  right_window = locator.params.l_locator.right_window
  dev          = locator_device(locator)
  rng          = random.Random(SEED)
  totals       = defaultdict(Counter)

  for row, source in prefetch_items(validation):
    tokens, labels = l_labels(row, rng, min_copy)
    if not labels:
      continue

    p_len    = prompt_length(row)
    cands    = build_candidates(tokens, p_len, labels, min_copy, right_window)
    x, q_all = encode_inputs(locator, source, tokens, labels)
    counts   = totals[row.get("domain", "data")]
    counts["labels"] += len(labels)

    with gpu_autocast(dev):
      k, v = locator.project_kv(x, 0)
      for i, ((t, _, _), (ps, ovs, ls)) in enumerate(zip(labels, cands)):
        best_m = max(ls)
        is_pos = best_m >= min_copy
        counts["pos"] += int(is_pos)
        counts["neg"] += int(not is_pos)
        pairs = list(zip(ps, ovs))
        top   = locator.locate(k[: t], v[: t], pairs, q_all[i : i + 1], 1)
        found = top[0][0] if top else None
        if found is not None:
          m = ls[ps.index(found)]
          counts["tp"]      += int(is_pos)
          counts["fp"]      += int(not is_pos)
          counts["opt_hit"] += int(is_pos and m == best_m)
      losses = locator.loss(x, labels, q_all, cands)
      counts["loss"] += sum(val.item() for val in losses.values())

  return totals

def validate_l(locator, validation):
  totals = eval_l(locator, validation)
  for domain, c in sorted(totals.items()):
    tpr = c["tp"] / max(c["pos"], 1)
    fpr = c["fp"] / max(c["neg"], 1)
    opt = c["opt_hit"] / max(c["pos"], 1)
    print(
      f"val {domain} tpr={tpr:.3f} fpr={fpr:.3f} opt={opt:.3f}",
      flush=True,
    )
  return print_val_loss(totals)

def main():
  args = build_parser(ROOT / "checkpoints/l_locator.pt").parse_args()
  train, validation, d_model = prepare_splits(args)

  params  = Params(model=Model(hidden_size=d_model))
  locator = LLocator(params).cuda()

  def step(item, x, q, n, bs):
    return backward_l(
      locator, x, q, item["labels"], item["candidates"], n, bs,
    )

  run_training(
    locator, train, validation, args,
    make_l_item(params.spec.min_copy, params.l_locator.right_window),
    step, validate_l, batch_limit=params.l_locator.label_batch_size,
  )

if __name__ == "__main__":
  main()
