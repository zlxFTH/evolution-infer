import argparse
from collections import Counter, defaultdict
from itertools import repeat
import math
from pathlib import Path
import random

import torch

from evo_infer.params import Model, Params, RLocator as RParams
from evo_infer.r_locator import RLocator
from ..utils.common import CACHE_DIR, ROOT, load_jsonl
from ..utils.data import build_labels, positive_labels
from ..utils.features import (
  HiddenExtractor, cache_features, encode_inputs, gpu_autocast, load_hidden,
  locator_device,
)

VAL_SEED   = 17
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

def load_splits(valid_path, test_path, model, cache, limit):
  val_rows  = load_jsonl(valid_path, limit) if valid_path else []
  test_rows = load_jsonl(test_path, limit) if test_path else []
  all_rows  = val_rows + test_rows

  if cache is None:
    ext     = HiddenExtractor(model)
    val_src = repeat(ext)
    tst_src = repeat(ext)
    d_model = ext.d_model
  else:
    paths   = cache_features(all_rows, model, cache)
    n       = len(val_rows)
    val_src = paths[:n]
    tst_src = paths[n:]
    d_model = load_hidden(paths[0])[0].size(-1)

  return list(zip(val_rows, val_src)), list(zip(test_rows, tst_src)), d_model

def _record(counts, l, r, end):
  counts["n"]     += 1
  counts["exact"] += end == r
  counts["long"]  += end > r
  counts["true"]  += r - l
  counts["acc"]   += min(end, r) - l
  counts["waste"] += max(end - r, 0)
  counts["miss"]  += max(r - end, 0)

def _format_row(label, c):
  n = max(c["n"], 1)
  return (
    f"{label:<10s} n={c['n']:4d} exact={c['exact'] / n:.3f} "
    f"long={c['long'] / n:.3f} acc={c['acc'] / n:5.1f}/{c['true'] / n:<5.1f} "
    f"waste={c['waste'] / n:4.1f} miss={c['miss'] / n:4.1f} "
    f"mae={(c['waste'] + c['miss']) / n:4.1f}"
  )

@torch.no_grad()
def sweep_thresholds(locator, items, labels_per_row, thresholds=THRESHOLDS):
  locator.eval()

  rng      = random.Random(VAL_SEED)
  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  logits   = [math.log(p / (1.0 - p)) for p in thresholds]
  totals   = [Counter() for _ in thresholds]

  for row, source in items:
    tokens, labels = build_labels(row, rng, labels_per_row, min_copy)
    positives      = positive_labels(labels)
    if not positives:
      continue

    x, q_all = encode_inputs(locator, source, tokens, positives)
    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(positives):
        s = locator.forward_scores(x, l, t, q_all[i : i + 1])[min_copy :]
        for th, counts in zip(logits, totals):
          hits = (s > th).nonzero()
          end  = l + min_copy + hits[0].item() if hits.numel() else t
          _record(counts, l, r, end)

  best_p, best_mae = thresholds[0], math.inf
  for p, c in zip(thresholds, totals):
    print(_format_row(f"p={p:.1f}", c), flush=True)
    mae = (c["waste"] + c["miss"]) / max(c["n"], 1)
    if mae < best_mae:
      best_p, best_mae = p, mae
  print(f"best_threshold={best_p:.1f} (mae={best_mae:.2f})", flush=True)
  return best_p

@torch.no_grad()
def evaluate(locator, items, labels_per_row):
  locator.eval()

  rng      = random.Random(VAL_SEED)
  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  by_dom   = defaultdict(Counter)

  for row, source in items:
    tokens, labels = build_labels(row, rng, labels_per_row, min_copy)
    positives      = positive_labels(labels)
    if not positives:
      continue

    x, q_all = encode_inputs(locator, source, tokens, positives)
    counts   = by_dom[row.get("domain", "data")]
    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(positives):
        end = locator.locate(x[:t], l, q_all[i : i + 1])
        _record(counts, l, r, end)
      counts["loss"] += locator.loss(x, positives, q_all).item()

  overall = Counter()
  for dom, c in sorted(by_dom.items()):
    print(_format_row(dom, c), flush=True)
    overall.update(c)
  loss = overall["loss"] / max(overall["n"], 1)
  print(f"{_format_row('ALL', overall)} loss={loss:.4f}", flush=True)
  return by_dom

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/r_locator.pt")
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--valid", type=Path)
  p.add_argument("--test", type=Path)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--labels", type=int, default=100)
  p.add_argument("--threshold", type=float)
  p.add_argument("--limit", type=int)
  args = p.parse_args()
  assert args.valid or args.test, "pass --valid and/or --test"

  val_items, test_items, d_model = load_splits(
    args.valid, args.test, args.model, args.cache, args.limit,
  )
  thresh = (
    args.threshold if args.threshold is not None else RParams().stop_threshold
  )
  params = Params(
    model=Model(hidden_size=d_model),
    r_locator=RParams(stop_threshold=thresh),
  )
  locator = RLocator(params).cuda()
  locator.load_state_dict(
    torch.load(args.ckpt, map_location="cpu", weights_only=True),
  )

  if val_items:
    if args.threshold is None:
      print("--- sweep on valid ---", flush=True)
      thresh = sweep_thresholds(locator, val_items, args.labels)
      locator.params.r_locator.stop_threshold = thresh
    elif not test_items:
      print(f"--- valid (stop_threshold={thresh:.2f}) ---", flush=True)
      evaluate(locator, val_items, args.labels)

  if test_items:
    print(f"--- test (stop_threshold={thresh:.2f}) ---", flush=True)
    evaluate(locator, test_items, args.labels)

if __name__ == "__main__":
  main()
