import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from evo_infer.params import Model, Params, Spec
from evo_infer.r_locator import RLocator
from scripts.build_cache import (
  DATASET_DIR, DISPLAY_NAMES, DOMAINS, build_cache, clean_cache_dirs,
  load_split_rows,
)
from train.r_locator.eval import (
  THRESHOLDS, _format_row, _record, _summarize, sweep_thresholds,
)
from train.r_locator.train import backward_r, make_r_item, r_labels
from train.utils.common import CACHE_DIR, SEED, save_checkpoint
from train.utils.data import LocatorDataset
from train.utils.features import (
  encode_inputs, gpu_autocast, locator_device, prefetch_items,
)
from train.utils.runner import GRAD_CLIP

LEN_BUCKETS = (
  ("5-16",   5,   16),
  ("17-64",  17,  64),
  ("65-512", 65,  512),
  ("512+",   513, 10**9),
)

def _bucket_name(length):
  for name, lo, hi in LEN_BUCKETS:
    if lo <= length <= hi:
      return name
  return LEN_BUCKETS[-1][0]

def _dataset_stats(splits, min_copy):
  out = {}
  for name, rows in splits.items():
    by_dom = defaultdict(lambda: {"rows": 0, "labels": 0})
    for row in rows:
      dom = DISPLAY_NAMES[row["_domain"]]
      by_dom[dom]["rows"]   += 1
      by_dom[dom]["labels"] += len(r_labels(row, min_copy)[1])
    total = {
      "rows":   sum(v["rows"] for v in by_dom.values()),
      "labels": sum(v["labels"] for v in by_dom.values()),
    }
    out[name] = {**dict(sorted(by_dom.items())), "Overall": total}
  return out

def _save_report(path, report):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".json.tmp")
  tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  tmp.replace(path)

def _to_bf16_eval(locator):
  bf16 = RLocator(locator.params).cuda().bfloat16().eval()
  bf16.load_state_dict(locator.state_dict())
  return bf16

@torch.no_grad()
def eval_split(locator, items, cost_ratio, measure_latency=False):
  locator.eval()

  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  by_dom   = defaultdict(Counter)
  by_len   = defaultdict(Counter)
  by_think = defaultdict(Counter)
  overall  = Counter()
  lat_ms   = []

  if measure_latency and dev.type == "cuda":
    d  = locator.params.spec.locator_dim
    n  = locator.params.r_locator.scan_chunk + 1
    wx = torch.zeros(n, d, device=dev, dtype=torch.bfloat16)
    wq = torch.zeros(1, d, device=dev, dtype=torch.bfloat16)
    with gpu_autocast(dev):
      locator.locate(wx, 0, wq)
    torch.cuda.synchronize()

  for row, source in prefetch_items(items):
    tokens, labels = r_labels(row, min_copy)
    if not labels:
      continue

    x, q_all = encode_inputs(locator, source, tokens, labels)
    dom      = DISPLAY_NAMES[row["_domain"]]
    mode     = "cot_on" if row.get("thinking", False) else "cot_off"

    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(labels):
        if measure_latency and dev.type == "cuda":
          torch.cuda.synchronize()
          t0  = time.perf_counter()
          end = locator.locate(x[:t], l, q_all[i : i + 1])
          torch.cuda.synchronize()
          lat_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
          end = locator.locate(x[:t], l, q_all[i : i + 1])

        bname = _bucket_name(r - l)
        for c in (by_dom[dom], by_len[bname], by_think[mode], overall):
          _record(c, l, r, end)

      loss = locator.loss(x, labels, q_all).item()
      by_dom[dom]["loss"]   += loss
      by_think[mode]["loss"] += loss
      overall["loss"]       += loss

  dom_sum = {}
  for dom in DOMAINS:
    name = DISPLAY_NAMES[dom]
    if name in by_dom:
      dom_sum[name] = _summarize(by_dom[name], cost_ratio)
  dom_sum["Overall"] = _summarize(overall, cost_ratio)

  len_sum = {
    name: _summarize(by_len[name], cost_ratio)
    for name, _, _ in LEN_BUCKETS if name in by_len
  }
  think_sum = {
    k: _summarize(by_think[k], cost_ratio)
    for k in ("cot_on", "cot_off") if k in by_think
  }

  out = {
    "by_domain":     dom_sum,
    "by_len_bucket": len_sum,
    "by_thinking":   think_sum,
  }
  if lat_ms:
    lat_ms.sort()
    m = len(lat_ms)
    out["locate_latency_ms"] = {
      "count": m,
      "mean":  sum(lat_ms) / m,
      "p50":   lat_ms[m // 2],
      "p95":   lat_ms[int(m * 0.95)],
      "p99":   lat_ms[int(m * 0.99)],
    }
  return out

def _print_eval(title, res):
  print(f"=== {title} ===", flush=True)
  for name, s in res["by_domain"].items():
    print(_format_row(name, s), flush=True)
  print("--- by copy length ---", flush=True)
  for name, s in res["by_len_bucket"].items():
    print(_format_row(name, s), flush=True)
  if "locate_latency_ms" in res:
    lat = res["locate_latency_ms"]
    print(
      f"locate latency (ms): mean={lat['mean']:.3f} p50={lat['p50']:.3f} "
      f"p95={lat['p95']:.3f} p99={lat['p99']:.3f}",
      flush=True,
    )

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/r_locator.pt",
  )
  p.add_argument(
    "--report", type=Path, default=ROOT / "results/train_r_locator_report.json",
  )
  p.add_argument("--epochs", type=int, default=12)
  p.add_argument("--patience", type=int, default=3)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=3e-4)
  defaults = Params()
  p.add_argument(
    "--cost-ratio", type=float,
    default=defaults.scheduler.max_seqs * defaults.spec.verify_cost,
  )
  p.add_argument("--limit", type=int)
  p.add_argument("--skip-test", action="store_true")
  args = p.parse_args()

  torch.manual_seed(SEED)
  train0 = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1 = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)
  tst_rows = (
    [] if args.skip_test
    else load_split_rows(args.dataset, "test", limit=args.limit)
  )
  assert train0 and train1, "run scripts/dataset/partition_dataset.py first"

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  params  = Params(model=Model(hidden_size=d_model))
  locator = RLocator(params).cuda()
  dev        = locator_device(locator)
  num_params = sum(x.numel() for x in locator.parameters())

  min_copy    = params.spec.min_copy
  batch_limit = params.r_locator.label_batch_size
  make_item   = make_r_item(min_copy)
  shards      = (train0, train1)
  steps_ep    = (
    math.ceil(len(train0) / args.grad_accum)
    + math.ceil(len(train1) / args.grad_accum)
  )
  total_steps = args.epochs * steps_ep

  opt   = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

  report = {
    "config": {
      "seed":        SEED,
      "d_model":     d_model,
      "locator_dim": params.spec.locator_dim,
      "num_heads":   params.r_locator.num_heads,
      "min_copy":    min_copy,
      "scan_chunk":  params.r_locator.scan_chunk,
      "num_params":  num_params,
      "epochs":      args.epochs,
      "patience":    args.patience,
      "grad_accum":  args.grad_accum,
      "workers":     args.workers,
      "lr":          args.lr,
      "cost_ratio":  args.cost_ratio,
    },
    "dataset_stats": _dataset_stats(
      {"train_shard0": train0, "train_shard1": train1,
       "valid": val_rows, "test": tst_rows},
      min_copy,
    ),
    "train_steps": [],
    "val_epochs":  [],
  }
  _save_report(args.report, report)
  print(
    f"[init] RLocator params={num_params / 1e6:.2f}M steps={total_steps} "
    f"train={len(train0)}+{len(train1)} valid={len(val_rows)} "
    f"test={len(tst_rows)}",
    flush=True,
  )

  step, stale, best, best_ep = 0, 0, math.inf, 0
  t_start = time.perf_counter()

  def flush(batch, epoch, shard_id):
    nonlocal step
    items = [it for it in batch if it is not None]
    n     = sum(len(it["labels"]) for it in items)
    if not n:
      return

    totals = Counter()
    opt.zero_grad(set_to_none=True)
    for it in items:
      labels = it["labels"]
      x, q   = encode_inputs(locator, it["hidden_source"], it["tokens"], labels)
      bs     = min(batch_limit, len(labels))
      totals.update(backward_r(locator, x, labels, n, bs, q))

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
        f"[ep {epoch + 1}/{args.epochs} s{shard_id}] "
        f"step {step}/{total_steps} loss={loss_val:.4f} lr={lr:.2e}",
        flush=True,
      )

  for epoch in range(args.epochs):
    ep_t0 = time.perf_counter()
    # 蛇形交替 0->1, 1->0, ... 每轮只重抽 1 次 shard
    order = (0, 1) if epoch % 2 == 0 else (1, 0)
    for shard_id in order:
      shard_items, _ = build_cache(
        shards[shard_id], args.model, args.cache, f"train_shard{shard_id}",
        clean_dirs=(f"train_shard{1 - shard_id}",),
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

    val_res  = eval_split(_to_bf16_eval(locator), val_items, args.cost_ratio)
    overall  = val_res["by_domain"]["Overall"]
    val_loss = overall["loss"]
    ep_sec   = time.perf_counter() - ep_t0
    print(
      f"[epoch {epoch + 1}/{args.epochs}] time={ep_sec:.1f}s "
      f"{_format_row('VAL', overall)}",
      flush=True,
    )
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(ep_sec, 1), **overall,
    })

    if val_loss < best:
      best, best_ep, stale = val_loss, epoch + 1, 0
      save_checkpoint(locator, args.output)
    else:
      stale += 1

    report["best_epoch"]    = best_ep
    report["best_val_loss"] = best
    _save_report(args.report, report)

    if stale >= args.patience:
      print(
        f"[early stop] best epoch={best_ep} val_loss={best:.6f}", flush=True,
      )
      break

  # 加载最优权重做阈值搜索与最终测试
  assert best_ep > 0, "no checkpoint saved"
  locator.load_state_dict(
    torch.load(args.output, map_location="cpu", weights_only=True),
  )
  bf16_loc = _to_bf16_eval(locator)
  print("--- threshold sweep on valid ---", flush=True)
  best_p, sweep_rows = sweep_thresholds(
    bf16_loc, val_items, args.cost_ratio, THRESHOLDS,
  )
  bf16_loc.params.r_locator.stop_threshold = best_p
  report["threshold_sweep"] = sweep_rows
  report["best_threshold"]  = best_p
  _save_report(args.report, report)

  if tst_rows:
    test_items, _ = build_cache(
      tst_rows, args.model, args.cache, "test",
      clean_dirs=("train_shard0", "train_shard1"),
    )
    test_res = eval_split(
      bf16_loc, test_items, args.cost_ratio, measure_latency=True,
    )
    _print_eval(f"TEST (stop_threshold={best_p:.2f})", test_res)
    report["test"] = test_res
    _save_report(args.report, report)

  clean_cache_dirs(args.cache, args.model, ("train_shard0", "train_shard1"))
  print(f"done! report saved to {args.report}", flush=True)

if __name__ == "__main__":
  main()
