import argparse
from collections import Counter
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evo_infer.params import Model, Params, RLocator as RParams
from evo_infer.r_locator import RLocator
from scripts.build_cache import (
  DATASET_DIR, DISPLAY_NAMES, build_cache, clean_cache_dirs, load_split_rows,
)
from scripts.train_r_locator import (
  LEN_BUCKETS, _bucket_name, _print_eval, _save_report, _to_bf16_eval,
  eval_split,
)
from train.r_locator.eval import THRESHOLDS, sweep_thresholds
from train.r_locator.train import r_labels
from train.utils.common import CACHE_DIR, SEED, save_checkpoint
from train.utils.data import LocatorDataset
from train.utils.features import encode_inputs, locator_device
from train.utils.runner import GRAD_CLIP, backward_chunks

EVAL_COST_RATIOS = (0.01, 0.05, 0.20)
WEIGHT_BOUNDS    = (0.5, 4.0)
WARMUP_RATIO     = 0.05
MIN_LR_RATIO     = 0.1

def build_label_weights(rows, min_copy, alpha):
  counts = Counter()
  for row in rows:
    dom = DISPLAY_NAMES[row["_domain"]]
    for _, l, r in r_labels(row, min_copy)[1]:
      counts[(dom, _bucket_name(r - l))] += 1

  total = sum(counts.values())
  assert total > 0, "no training labels found"
  if alpha <= 0.0:
    return {k: 1.0 for k in counts}

  lo, hi = WEIGHT_BOUNDS
  raw    = {k: c ** (-alpha) for k, c in counts.items()}
  mean_w = sum(counts[k] * raw[k] for k in counts) / total
  clamped = {k: min(max(raw[k] / mean_w, lo), hi) for k in counts}
  norm    = total / sum(counts[k] * clamped[k] for k in counts)
  return {k: clamped[k] * norm for k in counts}

def make_ft_item(min_copy, weight_map):
  def build(row, _rng):
    tokens, labels = r_labels(row, min_copy)
    if not labels:
      return None
    dom = DISPLAY_NAMES[row["_domain"]]
    w   = [weight_map[(dom, _bucket_name(r - l))] for _, l, r in labels]
    return {"tokens": tokens, "labels": labels, "weights": w}

  return build

def weighted_r_loss(locator, x, labels, q, weights, len_pow, neg_focal):
  min_copy = locator.params.spec.min_copy
  total    = x.new_zeros((), dtype=torch.float32)

  for i, ((t, l, r), w) in enumerate(zip(labels, weights)):
    end = min(r + 1, t)
    if end - l <= min_copy:
      continue
    s       = locator.forward_scores(x, l, end, q[i : i + 1])[min_copy :]
    targets = torch.zeros_like(s)
    if r < t:
      targets[-1] = 1.0
    bce = F.binary_cross_entropy_with_logits(s, targets, reduction="none")
    if neg_focal > 0.0:
      p     = s.detach().float().sigmoid()
      focal = torch.where(targets > 0.5, 1.0, 1.0 + neg_focal * p)
      bce   = bce * focal
    scale = w / (s.numel() ** len_pow) if len_pow > 0.0 else w
    total = total + bce.sum() * scale
  return total

def backward_ft(locator, x, labels, weights, n_w, bs, q, len_pow, neg_focal):
  return backward_chunks(
    x, q, labels, n_w, bs,
    lambda f, y, qc, sl: {
      "end": weighted_r_loss(
        locator, f, y, qc, weights[sl], len_pow, neg_focal,
      ),
    },
  )

def _speedup(acc, waste, cost_ratio):
  return acc / (1.0 + cost_ratio * (acc + waste - 1.0))

def _oracle_pct(s, cost_ratio):
  t = s["true"]
  return s["speedup"] / _speedup(t, 0.0, cost_ratio) * 100.0

def _multi_c_oracle(sweep_rows, cost_ratios):
  out = {}
  for c in cost_ratios:
    best_p, best_sp, oracle = THRESHOLDS[0], -math.inf, 1.0
    for row in sweep_rows:
      oracle = _speedup(row["true"], 0.0, c)
      sp     = _speedup(row["acc"], row["waste"], c)
      if sp > best_sp:
        best_p, best_sp = row["threshold"], sp
    out[str(c)] = {
      "best_threshold": best_p,
      "speedup":        best_sp,
      "oracle":         oracle,
      "oracle_pct":     best_sp / oracle * 100.0,
    }
  mean_pct = sum(v["oracle_pct"] for v in out.values()) / len(out)
  return mean_pct, out

def eval_valid_full(locator, val_items, cost_ratio, title):
  bf16 = _to_bf16_eval(locator)
  print(f"--- {title}: threshold sweep on valid ---", flush=True)
  best_p, sweep_rows = sweep_thresholds(bf16, val_items, cost_ratio, THRESHOLDS)
  mean_pct, multi_c  = _multi_c_oracle(sweep_rows, EVAL_COST_RATIOS)

  bf16.params.r_locator.stop_threshold = best_p
  res = eval_split(bf16, val_items, cost_ratio)
  _print_eval(f"{title} VALID (p={best_p:.2f})", res)
  print(
    f"[{title}] multi-c oracle={mean_pct:.2f}% "
    + " ".join(
      f"c={k}:p={v['best_threshold']:.2f}({v['oracle_pct']:.1f}%)"
      for k, v in multi_c.items()
    ),
    flush=True,
  )
  return {
    "best_threshold":  best_p,
    "multi_c_oracle":  mean_pct,
    "by_cost_ratio":   multi_c,
    "threshold_sweep": sweep_rows,
    **res,
  }

def _print_delta(title, base, cur, cost_ratio):
  print(f"=== DELTA vs BASELINE ({title}, c={cost_ratio}) ===", flush=True)
  for sec, keys in (
    ("by_len_bucket", [name for name, _, _ in LEN_BUCKETS]),
    ("by_domain",     list(base["by_domain"].keys())),
  ):
    for k in keys:
      if k not in base[sec] or k not in cur[sec]:
        continue
      b, n = base[sec][k], cur[sec][k]
      bo, no = _oracle_pct(b, cost_ratio), _oracle_pct(n, cost_ratio)
      bs = 1.0 - b["exact"] - b["long"]
      ns = 1.0 - n["exact"] - n["long"]
      print(
        f"{k:<18s} oracle={bo:5.1f}%->{no:5.1f}% ({no - bo:+5.1f}%) "
        f"sp={b['speedup']:5.2f}x->{n['speedup']:5.2f}x "
        f"exact={b['exact']:.3f}->{n['exact']:.3f} "
        f"short={bs:.3f}->{ns:.3f}",
        flush=True,
      )

def _lr_lambda(total_steps):
  warmup = max(int(total_steps * WARMUP_RATIO), 1)
  decay  = max(total_steps - warmup, 1)

  def fn(step):
    if step < warmup:
      return (step + 1) / warmup
    prog = min((step - warmup) / decay, 1.0)
    cos  = 0.5 * (1.0 + math.cos(math.pi * prog))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cos

  return fn

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--init", type=Path, default=ROOT / "checkpoints/r_locator.pt",
  )
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/r_locator_ft.pt",
  )
  p.add_argument(
    "--report", type=Path,
    default=ROOT / "results/finetune_r_locator_report.json",
  )
  p.add_argument("--epochs", type=int, default=2)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=5e-5)
  p.add_argument("--weight-decay", type=float, default=0.05)
  p.add_argument("--reweight-alpha", type=float, default=0.4)
  p.add_argument("--len-pow", type=float, default=0.25)
  p.add_argument("--neg-focal", type=float, default=2.0)
  p.add_argument(
    "--cost-ratio", type=float, default=RParams().verify_cost_ratio,
  )
  p.add_argument("--limit", type=int)
  p.add_argument("--run-test", action="store_true")
  args = p.parse_args()

  assert args.init.is_file(), f"missing base checkpoint: {args.init}"
  assert args.init.resolve() != args.output.resolve(), (
    "--output must not overwrite --init"
  )

  torch.manual_seed(SEED)
  train0   = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1   = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)
  tst_rows = (
    load_split_rows(args.dataset, "test", limit=args.limit)
    if args.run_test else []
  )
  assert train0 and train1, "run scripts/dataset/partition_dataset.py first"

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  params  = Params(model=Model(hidden_size=d_model))
  locator = RLocator(params).cuda()
  locator.load_state_dict(
    torch.load(args.init, map_location="cpu", weights_only=True),
  )
  dev = locator_device(locator)

  min_copy    = params.spec.min_copy
  batch_limit = params.r_locator.label_batch_size
  weight_map  = build_label_weights(
    train0 + train1, min_copy, args.reweight_alpha,
  )
  make_item   = make_ft_item(min_copy, weight_map)
  shards      = (train0, train1)
  steps_ep    = (
    math.ceil(len(train0) / args.grad_accum)
    + math.ceil(len(train1) / args.grad_accum)
  )
  total_steps = args.epochs * steps_ep

  opt = torch.optim.AdamW(
    locator.parameters(), lr=args.lr, weight_decay=args.weight_decay,
  )
  sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(total_steps))

  print("=== (domain, bucket) sample weights ===", flush=True)
  for (dom, b), w in sorted(weight_map.items()):
    if b == "17-64" or w >= 2.0 or w <= 0.7:
      print(f"  {dom:<20s} {b:<7s} w={w:.2f}", flush=True)

  base_val = eval_valid_full(locator, val_items, args.cost_ratio, "BASELINE")
  best_score, best_ep = base_val["multi_c_oracle"], 0

  report = {
    "config": {
      "seed":           SEED,
      "init":           str(args.init),
      "output":         str(args.output),
      "epochs":         args.epochs,
      "grad_accum":     args.grad_accum,
      "workers":        args.workers,
      "lr":             args.lr,
      "weight_decay":   args.weight_decay,
      "reweight_alpha": args.reweight_alpha,
      "len_pow":        args.len_pow,
      "neg_focal":      args.neg_focal,
      "cost_ratio":     args.cost_ratio,
    },
    "bucket_weights": {
      f"{d}|{b}": round(w, 4) for (d, b), w in weight_map.items()
    },
    "baseline_valid": base_val,
    "train_steps":    [],
    "val_epochs":     [],
    "best_epoch":     0,
    "best_score":     best_score,
  }
  _save_report(args.report, report)

  step, t_start = 0, time.perf_counter()

  def flush(batch, epoch, shard_id):
    nonlocal step
    items = [it for it in batch if it is not None]
    n_w   = sum(sum(it["weights"]) for it in items)
    if n_w <= 0.0:
      return

    totals = Counter()
    opt.zero_grad(set_to_none=True)
    for it in items:
      labels = it["labels"]
      x, q   = encode_inputs(locator, it["hidden_source"], it["tokens"], labels)
      bs     = min(batch_limit, len(labels))
      totals.update(backward_ft(
        locator, x, labels, it["weights"], n_w, bs, q,
        args.len_pow, args.neg_focal,
      ))

    if not totals:
      return
    torch.nn.utils.clip_grad_norm_(locator.parameters(), GRAD_CLIP)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    step += 1

    loss_val = float(totals["end"].item())
    elapsed  = time.perf_counter() - t_start
    report["train_steps"].append({
      "step": step, "epoch": epoch + 1, "shard": shard_id,
      "loss": round(loss_val, 6), "lr": lr, "elapsed_s": round(elapsed, 2),
    })
    if step == 1 or step % 10 == 0 or step == total_steps:
      print(
        f"[ft ep {epoch + 1}/{args.epochs} s{shard_id}] "
        f"step {step}/{total_steps} loss={loss_val:.4f} lr={lr:.2e}",
        flush=True,
      )

  for epoch in range(args.epochs):
    ep_t0 = time.perf_counter()
    order = (0, 1) if epoch % 2 == 0 else (1, 0)
    for j, shard_id in enumerate(order):
      clean = (
        ("test", f"train_shard{1 - shard_id}")
        if epoch == 0 and j == 0 and args.limit is None
        else (f"train_shard{1 - shard_id}",)
      )
      shard_items, _ = build_cache(
        shards[shard_id], args.model, args.cache, f"train_shard{shard_id}",
        clean_dirs=clean,
      )
      locator.train()
      ds = LocatorDataset(
        shard_items, make_item,
        SEED + (epoch * 2 + shard_id) * len(shard_items),
      )
      loader = DataLoader(
        ds, batch_size=None, shuffle=True, num_workers=args.workers,
        pin_memory=dev.type == "cuda",
        prefetch_factor=2 if args.workers else None,
      )
      buf = []
      for item in loader:
        buf.append(item)
        if len(buf) == args.grad_accum:
          flush(buf, epoch, shard_id)
          buf.clear()
      if buf:
        flush(buf, epoch, shard_id)

    ep_sec = time.perf_counter() - ep_t0
    val_res = eval_valid_full(
      locator, val_items, args.cost_ratio, f"FT_EP{epoch + 1}",
    )
    _print_delta(f"ep {epoch + 1}", base_val, val_res, args.cost_ratio)
    score = val_res["multi_c_oracle"]
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(ep_sec, 1), **val_res,
    })
    if score > best_score:
      best_score, best_ep = score, epoch + 1
      save_checkpoint(locator, args.output)
    report["best_epoch"] = best_ep
    report["best_score"] = best_score
    _save_report(args.report, report)

  if tst_rows and best_ep > 0:
    locator.load_state_dict(
      torch.load(args.output, map_location="cpu", weights_only=True),
    )
    bf16 = _to_bf16_eval(locator)
    best_p = report["val_epochs"][best_ep - 1]["best_threshold"]
    bf16.params.r_locator.stop_threshold = best_p
    test_items, _ = build_cache(
      tst_rows, args.model, args.cache, "test",
      clean_dirs=("train_shard0", "train_shard1"),
    )
    test_res = eval_split(
      bf16, test_items, args.cost_ratio, measure_latency=True,
    )
    _print_eval(f"FT TEST (stop_threshold={best_p:.2f})", test_res)
    report["test"] = test_res
    _save_report(args.report, report)

  clean_cache_dirs(args.cache, args.model, ("train_shard0", "train_shard1"))
  print(
    f"done! best_epoch={best_ep} multi_c_oracle={best_score:.2f}% "
    f"(baseline={base_val['multi_c_oracle']:.2f}%) report={args.report}",
    flush=True,
  )

if __name__ == "__main__":
  main()
