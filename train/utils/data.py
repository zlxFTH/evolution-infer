from itertools import repeat
import random

import torch
from torch.utils.data import Dataset

from evo_infer.l_locator.training import candidate_batch_cpu
from .common import load_jsonl
from .features import (
  HiddenExtractor, cache_features, load_hidden, prompt_length, row_turns,
)

SEED        = 42
POS_RATIO   = 0.45
EARLY_RATIO = 0.35
HARD_RATIO  = 0.35

def build_labels(row, rng, count, min_copy):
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

def positive_labels(labels):
  return [x for x in labels if x[1] >= 0]

class LocatorDataset(Dataset):
  def __init__(
    self, items, min_copy, labels_per_row, seed, positive_only=False,
    with_candidates=False,
  ):
    self.items           = items
    self.min_copy        = min_copy
    self.labels_per_row  = labels_per_row
    self.seed            = seed
    self.positive_only   = positive_only
    self.with_candidates = with_candidates

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, source    = self.items[idx]
    rng            = random.Random(self.seed + idx)
    tokens, labels = build_labels(row, rng, self.labels_per_row, self.min_copy)
    if self.positive_only:
      labels = positive_labels(labels)
    if not labels:
      return None

    last = max(t for t, _, _ in labels)
    if not callable(source):
      source = tuple(h[:last].clone() for h in load_hidden(source))
    p_len = prompt_length(row)
    cands = (
      candidate_batch_cpu(tokens, p_len, labels, self.min_copy)
      if self.with_candidates else None
    )
    return {
      "prompt_len": p_len, "tokens": tokens, "hidden_source": source,
      "labels": labels, "candidates": cands,
    }

def prepare_splits(args):
  assert args.patience > 0, "--patience must be positive"
  rows = load_jsonl(args.data, args.limit)
  val_rows = (
    load_jsonl(args.validation_data) if args.validation_data is not None else []
  )
  print(f"rows={len(rows)}", flush=True)

  torch.manual_seed(SEED)
  if args.validation_data is None:
    random.Random(SEED).shuffle(rows)
    val_size       = min(max(args.val_size, 0), len(rows) - 1)
    val_rows, rows = rows[:val_size], rows[val_size:]
  assert rows, "training set must be nonempty"

  if args.cache is None:
    ext       = HiddenExtractor(args.model)
    train_src = repeat(ext)
    val_src   = repeat(ext)
    d_model   = ext.d_model
  else:
    paths     = cache_features(rows + val_rows, args.model, args.cache)
    n         = len(rows)
    train_src = paths[:n]
    val_src   = paths[n:]
    d_model   = load_hidden(paths[0])[0].size(-1)

  return list(zip(rows, train_src)), list(zip(val_rows, val_src)), d_model
