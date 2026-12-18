from collections import Counter
import math
import random

import torch

from ..utils.common import gpu_autocast, model_device, SEED
from ..utils.features import prefetch_items
from ..utils.locator import encode_inputs
from .train import l_forward_scores, l_project_kv, make_l_item

TOP_K_RECALL = 4

FPR_BUCKETS = ("0", "1", "2", "3")

def _fpr_bucket(acc):
  return str(min(max(acc, 0), 3))

def _step_gain(m, min_copy, cost_ratio, undo_cost):
  if m >= min_copy:
    return (m - 1) * (1.0 - cost_ratio)
  return (m - 1) - cost_ratio * (min_copy - 1) - undo_cost

def record(
  counts, best_m, picked_m, is_pos, topk_hit, min_copy, cost_ratio, undo_cost,
):
  counts["n"]        += 1
  counts["num_pos"]  += int(is_pos)
  counts["num_neg"]  += int(not is_pos)
  if not is_pos:
    counts[f"neg_{_fpr_bucket(best_m - 1)}"] += 1
  counts["topk_hit"] += int(is_pos and topk_hit)
  counts["oracle"]   += max(
    0.0, _step_gain(best_m, min_copy, cost_ratio, undo_cost),
  )
  if picked_m is None:
    return
  counts["prop"]      += 1
  counts["tp"]        += int(is_pos)
  counts["fp"]        += int(not is_pos)
  if not is_pos:
    counts[f"fp_{_fpr_bucket(picked_m - 1)}"] += 1
    counts[f"fp_cond_{_fpr_bucket(best_m - 1)}"] += 1
  counts["valid_hit"] += int(picked_m >= min_copy)
  counts["opt_hit"]   += int(is_pos and picked_m == best_m)
  counts["saved"]     += _step_gain(picked_m, min_copy, cost_ratio, undo_cost)

def summarize(c):
  n       = max(c["n"], 1)
  num_pos = max(c["num_pos"], 1)
  num_neg = max(c["num_neg"], 1)
  prop    = max(c["prop"], 1)
  orc     = c["oracle"]
  out     = {
    "n":          int(c["n"]),
    "num_pos":    int(c["num_pos"]),
    "num_neg":    int(c["num_neg"]),
    "tpr":        c["tp"] / num_pos,
    "fpr":        c["fp"] / num_neg,
    **{f"fpr_{b}": c[f"fp_{b}"] / num_neg for b in FPR_BUCKETS},
    **{
      f"fpr_cond_{b}": c[f"fp_cond_{b}"] / max(c[f"neg_{b}"], 1)
      for b in FPR_BUCKETS
    },
    "valid_prec": c["valid_hit"] / prop,
    "opt_hit":    c["opt_hit"] / num_pos,
    "top4_rec":   c["topk_hit"] / num_pos,
    "oracle_pct": c["saved"] / orc if orc > 0 else 0.0,
  }
  for key in ("loss", "pos_loss", "neg_loss", "rank_loss"):
    if key in c:
      out[key] = c[key] / n
  return out

def format_row(label, s):
  parts = " ".join(f"{b}:{s[f'fpr_{b}']:.3f}" for b in FPR_BUCKETS)
  fpr_s = f"{s['fpr']:.3f}({parts})"
  line = (
    f"{label:<10s} n={s['n']:4d} tpr={s['tpr']:.3f} fpr={fpr_s} "
    f"prec={s['valid_prec']:.3f} opt={s['opt_hit']:.3f} "
    f"top4={s['top4_rec']:.3f} orc={s['oracle_pct'] * 100:5.1f}%"
  )
  return f"{line} loss={s['loss']:.4f}" if "loss" in s else line

def candidate_stats(locator, k, v, q, ps, ovs, lens):
  pos    = torch.tensor(ps, dtype=torch.long, device=k.device)
  ov     = torch.tensor(ovs, dtype=torch.long, device=k.device)
  t      = pos.new_full(pos.shape, len(k))
  scores = l_forward_scores(locator, k, v, pos, ov, t, q)
  best_i = int(scores.argmax().item())
  best_s = float(scores[best_i].item())
  best_m = max(lens)
  is_pos = best_m >= locator.params.spec.min_copy
  hit_k  = False
  if is_pos:
    top   = scores.topk(min(TOP_K_RECALL, scores.numel())).indices.tolist()
    hit_k = any(lens[idx] == best_m for idx in top)
  return best_s, lens[best_i], best_m, is_pos, hit_k

@torch.no_grad()
def sweep_thresholds(
  locator, items, cost_ratio, undo_cost, thresholds,
):
  locator.eval()

  min_copy     = locator.params.spec.min_copy
  make_item    = make_l_item(min_copy, locator.params.l_locator.right_window)
  dev          = model_device(locator)
  rng          = random.Random(SEED)
  logits       = [math.log(p / (1.0 - p)) for p in thresholds]
  totals       = [Counter() for _ in thresholds]

  for row, source in prefetch_items(items):
    item = make_item(row, rng)
    if item is None:
      continue
    labels, cands = item["labels"], item["candidates"]
    x, q_all = encode_inputs(locator, source, item["tokens"], labels)

    with gpu_autocast(dev):
      k, v = l_project_kv(locator, x, 0)
      for i, ((t, _, _), (ps, ovs, ls)) in enumerate(zip(labels, cands)):
        best_s, pred_m, best_m, is_pos, hit_k = candidate_stats(
          locator, k[:t], v[:t], q_all[i : i + 1], ps, ovs, ls,
        )
        for th, counts in zip(logits, totals):
          picked_m = pred_m if best_s > th else None
          record(
            counts, best_m, picked_m, is_pos, hit_k,
            min_copy, cost_ratio, undo_cost,
          )

  best_p, best_orc, rows = thresholds[0], -math.inf, []
  for p, c in zip(thresholds, totals):
    s = summarize(c)
    print(format_row(f"p={p:.2f}", s), flush=True)
    rows.append({"threshold": p, **s})
    if s["oracle_pct"] > best_orc:
      best_p, best_orc = p, s["oracle_pct"]
  print(
    f"best_threshold={best_p:.2f} (oracle_pct={best_orc * 100:.1f}%)",
    flush=True,
  )
  return best_p, rows
