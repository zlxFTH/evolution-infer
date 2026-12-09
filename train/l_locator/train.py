from collections import Counter, defaultdict
import random

import torch

from evo_infer.l_locator import (
  COARSE_WINDOW, DEFAULT_L_BACKEND, L_BACKENDS, N_HEADS,
  RIGHT_WINDOW, TOP_M, StartIndex, build_l_locator,
)
from evo_infer.l_locator.training import candidate_batch_cpu
from evo_infer.params import Spec
from ..utils.common import ROOT, SEED
from ..utils.data import LocatorDataset, prepare_splits
from ..utils.features import (
  encode_inputs, gpu_autocast, locator_device, row_turns,
)
from ..utils.runner import (
  backward_chunks, build_parser, print_val_loss, run_training,
)

POS_RATIO   = 0.45
EARLY_RATIO = 0.35
HARD_RATIO  = 0.35

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def l_labels(row, rng, count, min_copy):
  tokens, segments = [], []
  early, rest, seen, covered, bounds = [], [], set(), set(), set()

  for turn in row_turns(row):
    for seg, key in enumerate(("prompt", "cot", "output")):
      offset, ids = len(tokens), turn[f"{key}_ids"]
      tokens.extend(ids)
      segments.extend([seg] * len(ids))
      if not seg:
        continue
      for i, l, r in turn.get(f"copy_{key}", ()):
        start, size = offset + i, r - l
        for delta in range(size - min_copy + 1):
          label = (start + delta, l + delta, r)
          if label not in seen:
            seen.add(label)
            (early if delta < min_copy else rest).append(label)
        covered.update(range(start, start + size))
        bounds.add(start + size)

  hard, ordinary = [], []
  for t in range(min_copy, len(tokens)):
    if segments[t] and t not in covered:
      (hard if t in bounds else ordinary).append((t, -1, -1))

  def take(pool, n):
    return rng.sample(pool, min(n, len(pool))) if pool and n > 0 else []

  n_pos   = round(count * POS_RATIO)
  n_early = round(count * EARLY_RATIO)
  n_hard  = round(count * HARD_RATIO)
  labels  = (
    take(early, n_early) + take(rest, n_pos - n_early)
    + take(hard, n_hard) + take(ordinary, count - n_pos - n_hard)
  )
  if len(labels) < count:
    picked = set(labels)
    rem    = [a for a in early + rest + hard + ordinary if a not in picked]
    labels += take(rem, count - len(labels))
  return tokens, labels

def make_l_item(min_copy, labels_per_row):
  def build(row, rng):
    tokens, labels = l_labels(row, rng, labels_per_row, min_copy)
    if not labels:
      return None
    p_len = prompt_length(row)
    cands = candidate_batch_cpu(tokens, p_len, labels, min_copy)
    return {
      "prompt_len": p_len, "tokens": tokens, "labels": labels,
      "candidates": cands,
    }

  return build

def LDataset(items, min_copy, labels_per_row, seed):
  return LocatorDataset(items, make_l_item(min_copy, labels_per_row), seed)

def backward_l(
  locator, x, q, tokens, prompt_len, labels, candidates, n, batch_size,
):
  def loss_fn(f, y, qc, sl):
    cands = tuple(t[sl] for t in candidates)
    return locator.loss(f, tokens, prompt_len, y, qc, cands)

  return backward_chunks(x, q, labels, n, batch_size, loss_fn)

@torch.no_grad()
def eval_l(locator, validation, labels_per_row=32):
  locator.eval()
  rng    = random.Random(SEED)
  dev    = locator_device(locator)
  totals = defaultdict(Counter)

  for row, source in validation:
    tokens, labels = l_labels(row, rng, labels_per_row, locator.min_copy)
    if not labels:
      continue
    counts   = totals[row.get("domain", "data")]
    prompt   = row_turns(row)[0]["prompt_ids"]
    x, q_all = encode_inputs(locator, source, tokens, labels)
    with gpu_autocast(dev):
      cache = locator.prepare_eval(x)
    counts["labels"] += len(labels)
    index = StartIndex(prompt, locator.min_copy)
    for idx, (t, l, r) in sorted(enumerate(labels), key=lambda kv: kv[1][0]):
      index.extend(tokens[index.t:t])
      cands = index.candidates(tokens[t])
      if l >= 0:
        counts["positive"] += 1
        length = r - l
        ans    = tokens[t : t + length]
        counts["covered"] += any(
          p + length <= t and tokens[p : p + length] == ans for p, _ in cands
        )
      else:
        counts["negative"] += 1
      q = q_all[idx : idx + 1]
      with gpu_autocast(dev):
        found = locator.locate(x[:t], cands, None, q, cache, None)
      if found is not None:
        counts["proposed"] += 1
        counts["false_positive"] += l < 0
        n = locator.min_copy
        counts["matched"] += tokens[found : found + n] == tokens[t : t + n]
    raw   = candidate_batch_cpu(tokens, len(prompt), labels, locator.min_copy)
    cands = tuple(t.to(dev, non_blocking=True) for t in raw)
    with gpu_autocast(dev):
      losses = locator.loss(x, tokens, len(prompt), labels, q_all, cands)
    counts["loss"] += sum(v.item() for v in losses.values())
  return totals

def validate_l(locator, validation, labels_per_row=32):
  totals = eval_l(locator, validation, labels_per_row)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} recall={c['covered']}/{c['positive']} "
      f"prefix_match={c['matched']}/{c['proposed']}",
      flush=True,
    )
  return print_val_loss(totals)

def main():
  p = build_parser(ROOT / "checkpoints/l_locator.pt")
  p.add_argument("--labels", type=int, default=100)
  p.add_argument(
    "--backend", default=DEFAULT_L_BACKEND, choices=sorted(L_BACKENDS),
  )
  args = p.parse_args()
  train, validation, d_model = prepare_splits(args)
  locator = build_l_locator(
    args.backend, d_model=d_model, d=Spec().locator_dim,
    min_copy=Spec().min_copy, coarse_window=COARSE_WINDOW,
    right_window=RIGHT_WINDOW, top_m=TOP_M, n_heads=N_HEADS,
  ).cuda()
  dev = locator_device(locator)

  def step(item, x, q, n, bs):
    cands = tuple(t.to(dev, non_blocking=True) for t in item["candidates"])
    return backward_l(
      locator, x, q, item["tokens"], item["prompt_len"], item["labels"],
      cands, n, bs,
    )

  run_training(
    locator, train, validation, args,
    make_l_item(locator.min_copy, args.labels), step,
    lambda loc, val: validate_l(loc, val, args.labels),
    batch_limit=locator.label_batch_size,
  )

if __name__ == "__main__":
  main()
