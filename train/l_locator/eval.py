import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

import torch

from evo_infer.l_locator import LLocator
from evo_infer.params import Model, Params, Spec
from evo_infer.utils.index import build_candidates
from ..utils.common import CACHE_DIR, DATASET_DIR, ROOT, SEED, load_jsonl
from ..utils.features import (
  attach_cache, encode_inputs, gpu_autocast, locator_device, prefetch_items,
)
from .train import l_labels, prompt_length

THRESHOLDS   = (
  0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98,
)
TOP_K_RECALL = 4

def _step_gain(m, min_copy, cost_ratio, undo_cost):
  if m >= min_copy:
    return (m - 1) * (1.0 - cost_ratio)
  return (m - 1) - cost_ratio * (min_copy - 1) - undo_cost

def _record(
  counts, best_m, picked_m, is_pos, topk_hit, min_copy, cost_ratio, undo_cost,
):
  counts["n"]        += 1
  counts["num_pos"]  += int(is_pos)
  counts["num_neg"]  += int(not is_pos)
  counts["topk_hit"] += int(is_pos and topk_hit)
  counts["oracle"]   += max(
    0.0, _step_gain(best_m, min_copy, cost_ratio, undo_cost),
  )
  if picked_m is None:
    return
  counts["prop"]      += 1
  counts["tp"]        += int(is_pos)
  counts["fp"]        += int(not is_pos)
  counts["valid_hit"] += int(picked_m >= min_copy)
  counts["opt_hit"]   += int(is_pos and picked_m == best_m)
  counts["saved"]     += _step_gain(picked_m, min_copy, cost_ratio, undo_cost)

def _summarize(c):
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
    "valid_prec": c["valid_hit"] / prop,
    "opt_hit":    c["opt_hit"] / num_pos,
    "top4_rec":   c["topk_hit"] / num_pos,
    "oracle_pct": c["saved"] / orc if orc > 0 else 0.0,
  }
  for key in ("loss", "pos_loss", "neg_loss", "rank_loss"):
    if key in c:
      out[key] = c[key] / n
  return out

def _format_row(label, s):
  line = (
    f"{label:<10s} n={s['n']:4d} tpr={s['tpr']:.3f} fpr={s['fpr']:.3f} "
    f"prec={s['valid_prec']:.3f} opt={s['opt_hit']:.3f} "
    f"top4={s['top4_rec']:.3f} orc={s['oracle_pct'] * 100:5.1f}%"
  )
  return f"{line} loss={s['loss']:.4f}" if "loss" in s else line

def _topk_hit(scores, lens, best_m, k):
  top = scores.topk(min(k, scores.numel())).indices.tolist()
  return any(lens[idx] == best_m for idx in top)

@torch.no_grad()
def sweep_thresholds(
  locator, items, cost_ratio, undo_cost, thresholds=THRESHOLDS,
):
  locator.eval()

  min_copy     = locator.params.spec.min_copy
  right_window = locator.params.l_locator.right_window
  dev          = locator_device(locator)
  rng          = random.Random(SEED)
  logits       = [math.log(p / (1.0 - p)) for p in thresholds]
  totals       = [Counter() for _ in thresholds]

  for row, source in prefetch_items(items):
    tokens, labels = l_labels(row, rng, min_copy)
    if not labels:
      continue

    p_len    = prompt_length(row)
    cands    = build_candidates(tokens, p_len, labels, min_copy, right_window)
    x, q_all = encode_inputs(locator, source, tokens, labels)

    with gpu_autocast(dev):
      k, v = locator.project_kv(x, 0)
      for i, ((t, _, _), (ps, ovs, ls)) in enumerate(zip(labels, cands)):
        pos_t  = torch.tensor(ps, dtype=torch.long, device=dev)
        ov_t   = torch.tensor(ovs, dtype=torch.long, device=dev)
        t_t    = pos_t.new_full(pos_t.shape, t)
        scores = locator.forward_scores(
          k[: t], v[: t], pos_t, ov_t, t_t, q_all[i : i + 1],
        )
        best_i = int(scores.argmax().item())
        best_s = float(scores[best_i].item())
        best_m = max(ls)
        is_pos = best_m >= min_copy
        hit_k  = is_pos and _topk_hit(scores, ls, best_m, TOP_K_RECALL)
        for th, counts in zip(logits, totals):
          picked_m = ls[best_i] if best_s > th else None
          _record(
            counts, best_m, picked_m, is_pos, hit_k,
            min_copy, cost_ratio, undo_cost,
          )

  best_p, best_orc, rows = thresholds[0], -math.inf, []
  for p, c in zip(thresholds, totals):
    s = _summarize(c)
    print(_format_row(f"p={p:.2f}", s), flush=True)
    rows.append({"threshold": p, **s})
    if s["oracle_pct"] > best_orc:
      best_p, best_orc = p, s["oracle_pct"]
  print(
    f"best_threshold={best_p:.2f} (oracle_pct={best_orc * 100:.1f}%)",
    flush=True,
  )
  return best_p, rows

@torch.no_grad()
def evaluate(locator, items, cost_ratio, undo_cost):
  locator.eval()

  min_copy     = locator.params.spec.min_copy
  right_window = locator.params.l_locator.right_window
  thresh       = locator.params.l_locator.start_threshold
  th_logit     = math.log(thresh / (1.0 - thresh))
  dev          = locator_device(locator)
  rng          = random.Random(SEED)
  by_dom       = defaultdict(Counter)

  for row, source in prefetch_items(items):
    tokens, labels = l_labels(row, rng, min_copy)
    if not labels:
      continue

    p_len    = prompt_length(row)
    cands    = build_candidates(tokens, p_len, labels, min_copy, right_window)
    x, q_all = encode_inputs(locator, source, tokens, labels)
    counts   = by_dom[row.get("domain", "data")]

    with gpu_autocast(dev):
      k, v = locator.project_kv(x, 0)
      for i, ((t, _, _), (ps, ovs, ls)) in enumerate(zip(labels, cands)):
        pos_t    = torch.tensor(ps, dtype=torch.long, device=dev)
        ov_t     = torch.tensor(ovs, dtype=torch.long, device=dev)
        t_t      = pos_t.new_full(pos_t.shape, t)
        scores   = locator.forward_scores(
          k[: t], v[: t], pos_t, ov_t, t_t, q_all[i : i + 1],
        )
        best_i   = int(scores.argmax().item())
        best_s   = float(scores[best_i].item())
        best_m   = max(ls)
        is_pos   = best_m >= min_copy
        hit_k    = is_pos and _topk_hit(scores, ls, best_m, TOP_K_RECALL)
        picked_m = ls[best_i] if best_s > th_logit else None
        _record(
          counts, best_m, picked_m, is_pos, hit_k,
          min_copy, cost_ratio, undo_cost,
        )
      losses = locator.loss(x, labels, q_all, cands)
      p_loss = losses["pos"].item()
      n_loss = losses["neg"].item()
      r_loss = losses["rank"].item()
      counts["pos_loss"]  += p_loss
      counts["neg_loss"]  += n_loss
      counts["rank_loss"] += r_loss
      counts["loss"]      += p_loss + n_loss + r_loss

  overall, summary = Counter(), {}
  for dom, c in sorted(by_dom.items()):
    s            = _summarize(c)
    summary[dom] = s
    print(_format_row(dom, s), flush=True)
    overall.update(c)
  summary["ALL"] = _summarize(overall)
  print(_format_row("ALL", summary["ALL"]), flush=True)
  return summary

def main():
  defaults = Params()
  b        = defaults.scheduler.max_seqs
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/l_locator.pt")
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--valid", type=Path, default=DATASET_DIR / "valid.jsonl")
  p.add_argument("--test", type=Path, default=DATASET_DIR / "test.jsonl")
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--threshold", type=float)
  p.add_argument(
    "--cost-ratio", type=float, default=b * defaults.spec.verify_cost,
  )
  p.add_argument(
    "--undo-cost", type=float, default=b * defaults.spec.undo_cost,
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
    args.threshold if args.threshold is not None
    else defaults.l_locator.start_threshold
  )
  params = Params(
    model=Model(hidden_size=d_model),
    l_locator=LParams(start_threshold=thresh),
  )
  locator = LLocator(params).cuda()
  locator.load_state_dict(
    torch.load(args.ckpt, map_location="cpu", weights_only=True),
  )

  result = {
    "ckpt":        str(args.ckpt),
    "cost_ratio":  args.cost_ratio,
    "undo_cost": args.undo_cost,
  }
  if val_items:
    if args.threshold is None:
      print(
        f"--- sweep on valid (cost_ratio={args.cost_ratio}) ---", flush=True,
      )
      thresh, result["sweep"] = sweep_thresholds(
        locator, val_items, args.cost_ratio, args.undo_cost,
      )
      locator.params.l_locator.start_threshold = thresh
    elif not test_items:
      print(f"--- valid (start_threshold={thresh:.2f}) ---", flush=True)
      result["valid"] = evaluate(
        locator, val_items, args.cost_ratio, args.undo_cost,
      )

  result["threshold"] = thresh
  if test_items:
    print(f"--- test (start_threshold={thresh:.2f}) ---", flush=True)
    result["test"] = evaluate(
      locator, test_items, args.cost_ratio, args.undo_cost,
    )

  if args.save is not None:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"saved {args.save}", flush=True)

if __name__ == "__main__":
  main()
