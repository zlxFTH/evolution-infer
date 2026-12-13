import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch

from evo_infer.params import Model, Params, Spec
from evo_infer.r_locator import RLocator
from ..utils.common import CACHE_DIR, DATASET_DIR, ROOT, load_jsonl
from ..utils.features import (
  attach_cache, encode_inputs, gpu_autocast, locator_device, prefetch_items,
)
from .train import r_labels

THRESHOLDS = (
  0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98,
)

def _record(counts, l, r, end):
  counts["n"]     += 1
  counts["exact"] += end == r
  counts["long"]  += end > r
  counts["true"]  += r - l
  counts["acc"]   += min(end, r) - l
  counts["waste"] += max(end - r, 0)
  counts["miss"]  += max(r - end, 0)

def _summarize(c, cost_ratio):
  n    = max(c["n"], 1)
  cost = n + cost_ratio * (c["acc"] + c["waste"] - n)
  out  = {
    "n":       int(c["n"]),
    "exact":   c["exact"] / n,
    "long":    c["long"] / n,
    "acc":     c["acc"] / n,
    "true":    c["true"] / n,
    "waste":   c["waste"] / n,
    "miss":    c["miss"] / n,
    "mae":     (c["waste"] + c["miss"]) / n,
    "speedup": c["acc"] / cost,
  }
  if "loss" in c:
    out["loss"] = c["loss"] / n
  return out

def _format_row(label, s):
  line = (
    f"{label:<10s} n={s['n']:4d} exact={s['exact']:.3f} "
    f"long={s['long']:.3f} acc={s['acc']:5.1f}/{s['true']:<5.1f} "
    f"waste={s['waste']:4.1f} miss={s['miss']:4.1f} "
    f"speedup={s['speedup']:5.2f}x"
  )
  return f"{line} loss={s['loss']:.4f}" if "loss" in s else line

@torch.no_grad()
def sweep_thresholds(locator, items, cost_ratio, thresholds=THRESHOLDS):
  locator.eval()

  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  logits   = [math.log(p / (1.0 - p)) for p in thresholds]
  th_t     = torch.tensor(logits, device=dev)[:, None]
  totals   = [Counter() for _ in thresholds]

  for row, source in prefetch_items(items):
    tokens, labels = r_labels(row, min_copy)
    if not labels:
      continue

    x, q_all = encode_inputs(locator, source, tokens, labels)
    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(labels):
        s = locator.forward_scores(x, l, t, q_all[i : i + 1])[min_copy :]
        if s.numel():
          hits = s[None, :] > th_t
          ends = torch.where(
            hits.any(dim=1), l + min_copy + hits.int().argmax(dim=1), t,
          ).tolist()
        else:
          ends = [t] * len(logits)
        for end, counts in zip(ends, totals):
          _record(counts, l, r, end)

  best_p, best_sp, rows = thresholds[0], -math.inf, []
  for p, c in zip(thresholds, totals):
    s = _summarize(c, cost_ratio)
    print(_format_row(f"p={p:.2f}", s), flush=True)
    rows.append({"threshold": p, **s})
    if s["speedup"] > best_sp:
      best_p, best_sp = p, s["speedup"]
  print(f"best_threshold={best_p:.2f} (speedup={best_sp:.2f}x)", flush=True)
  return best_p, rows

@torch.no_grad()
def evaluate(locator, items, cost_ratio):
  locator.eval()

  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  by_dom   = defaultdict(Counter)

  for row, source in prefetch_items(items):
    tokens, labels = r_labels(row, min_copy)
    if not labels:
      continue

    x, q_all = encode_inputs(locator, source, tokens, labels)
    counts   = by_dom[row.get("domain", "data")]
    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(labels):
        end = locator.locate(x[:t], l, q_all[i : i + 1])
        _record(counts, l, r, end)
      counts["loss"] += locator.loss(x, labels, q_all).item()

  overall, summary = Counter(), {}
  for dom, c in sorted(by_dom.items()):
    s            = _summarize(c, cost_ratio)
    summary[dom] = s
    print(_format_row(dom, s), flush=True)
    overall.update(c)
  summary["ALL"] = _summarize(overall, cost_ratio)
  print(_format_row("ALL", summary["ALL"]), flush=True)
  return summary

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/r_locator.pt")
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--valid", type=Path, default=DATASET_DIR / "valid.jsonl")
  p.add_argument("--test", type=Path, default=DATASET_DIR / "test.jsonl")
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--threshold", type=float)
  defaults = Params()
  p.add_argument(
    "--cost-ratio", type=float,
    default=defaults.scheduler.max_seqs * defaults.spec.verify_cost,
  )
  p.add_argument("--save", type=Path)
  p.add_argument("--limit", type=int)
  args = p.parse_args()
  assert args.valid or args.test, "pass --valid and/or --test"

  need_valid = bool(args.valid) and (args.threshold is None or not args.test)
  val_rows   = load_jsonl(args.valid, args.limit) if need_valid else []
  test_rows  = load_jsonl(args.test, args.limit) if args.test else []
  (val_items, test_items), d_model = attach_cache(
    (val_rows, test_rows), args.model, args.cache,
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

  result = {"ckpt": str(args.ckpt), "cost_ratio": args.cost_ratio}
  if val_items:
    if args.threshold is None:
      print(
        f"--- sweep on valid (cost_ratio={args.cost_ratio}) ---", flush=True,
      )
      thresh, result["sweep"] = sweep_thresholds(
        locator, val_items, args.cost_ratio,
      )
      locator.params.r_locator.stop_threshold = thresh
    elif not test_items:
      print(f"--- valid (stop_threshold={thresh:.2f}) ---", flush=True)
      result["valid"] = evaluate(locator, val_items, args.cost_ratio)

  result["threshold"] = thresh
  if test_items:
    print(f"--- test (stop_threshold={thresh:.2f}) ---", flush=True)
    result["test"] = evaluate(locator, test_items, args.cost_ratio)

  if args.save is not None:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"saved {args.save}", flush=True)

if __name__ == "__main__":
  main()
