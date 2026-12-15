from collections import Counter
import math

import torch

from ..utils.common import gpu_autocast, model_device
from ..utils.features import prefetch_items
from ..utils.locator import encode_inputs
from .train import r_forward_scores, r_labels

def record(counts, l, r, end):
  counts["n"]     += 1
  counts["exact"] += end == r
  counts["long"]  += end > r
  counts["true"]  += r - l
  counts["acc"]   += min(end, r) - l
  counts["waste"] += max(end - r, 0)
  counts["miss"]  += max(r - end, 0)

def summarize(c, cost_ratio):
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

def format_row(label, s):
  line = (
    f"{label:<10s} n={s['n']:4d} exact={s['exact']:.3f} "
    f"long={s['long']:.3f} acc={s['acc']:5.1f}/{s['true']:<5.1f} "
    f"waste={s['waste']:4.1f} miss={s['miss']:4.1f} "
    f"speedup={s['speedup']:5.2f}x"
  )
  return f"{line} loss={s['loss']:.4f}" if "loss" in s else line

@torch.no_grad()
def sweep_thresholds(locator, items, cost_ratio, thresholds):
  locator.eval()

  min_copy = locator.params.spec.min_copy
  dev      = model_device(locator)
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
        s = r_forward_scores(locator, x, l, t, q_all[i : i + 1])[min_copy :]
        if s.numel():
          hits = s[None, :] > th_t
          ends = torch.where(
            hits.any(dim=1), l + min_copy + hits.int().argmax(dim=1), t,
          ).tolist()
        else:
          ends = [t] * len(logits)
        for end, counts in zip(ends, totals):
          record(counts, l, r, end)

  best_p, best_sp, rows = thresholds[0], -math.inf, []
  for p, c in zip(thresholds, totals):
    s = summarize(c, cost_ratio)
    print(format_row(f"p={p:.2f}", s), flush=True)
    rows.append({"threshold": p, **s})
    if s["speedup"] > best_sp:
      best_p, best_sp = p, s["speedup"]
  print(f"best_threshold={best_p:.2f} (speedup={best_sp:.2f}x)", flush=True)
  return best_p, rows
