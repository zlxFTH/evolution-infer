import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from evo_infer.copygen import CopyGenHeads
from evo_infer.ops.norm import rms_norm
from evo_infer.params import Model, Params
from scripts.build_cache import (
  DATASET_DIR, DISPLAY_NAMES, DOMAINS, load_split_rows,
)
from scripts.build_copygen_cache import (
  build_copygen_cache, clean_copygen_cache, load_final_hidden,
)
from scripts.train_r_locator import LEN_BUCKETS, _bucket_name
from train.copygen.eval import (
  format_len_row, format_row, predict_item, record_heads,
  record_length_buckets, record_rollout, summarize_copygen,
  summarize_len_bucket,
)
from train.copygen.train import (
  COPYGEN_DROPOUT, CopyGenDataset, copygen_labels, copygen_loss,
)
from train.utils.common import (
  CACHE_DIR, GRAD_CLIP, SEED, THRESHOLDS, gpu_autocast, model_device,
  save_checkpoint, save_report,
)

def _to_bf16_eval(heads):
  bf16 = CopyGenHeads(heads.params, dropout=0.0).cuda().bfloat16().eval()
  bf16.load_state_dict(heads.state_dict())
  return bf16

def _dataset_stats(splits, max_candidates, min_match, min_copy):
  out = {}
  for name, rows in splits.items():
    by_dom = defaultdict(lambda: {"rows": 0, "tokens": 0, "m_ge": 0, "pos": 0})
    for row in rows:
      dom  = DISPLAY_NAMES[row["_domain"]]
      item = copygen_labels(row, max_candidates, min_copy)
      by_dom[dom]["rows"] += 1
      if item is None:
        continue
      m, bl = item["matched"], item["best_lens"]
      by_dom[dom]["tokens"] += len(m)
      by_dom[dom]["m_ge"]   += sum(x >= min_match for x in m)
      by_dom[dom]["pos"]    += sum(
        x >= min_match and l >= min_copy for x, l in zip(m, bl)
      )
    total = {
      k: sum(v[k] for v in by_dom.values())
      for k in ("rows", "tokens", "m_ge", "pos")
    }
    out[name] = {**dict(sorted(by_dom.items())), "Overall": total}
  return out

@torch.no_grad()
def eval_split(
  heads, items, norm_w, cost_ratio, len_weight, measure_latency=False,
):
  heads.eval()
  cfg            = heads.params.copygen
  min_match      = cfg.min_match
  max_candidates = cfg.max_candidates
  th             = cfg.trigger_threshold
  min_copy       = heads.params.spec.min_copy
  dev            = model_device(heads)

  by_dom, by_len, by_think = (
    defaultdict(Counter), defaultdict(Counter), defaultdict(Counter),
  )
  overall, lat_ms = Counter(), []

  if measure_latency and dev.type == "cuda":
    d  = heads.params.model.hidden_size
    wh = torch.zeros(1, d, device=dev, dtype=torch.bfloat16)
    with gpu_autocast(dev):
      heads(wh, min_match)
    torch.cuda.synchronize()

  for row, source in items:
    item = copygen_labels(row, max_candidates, min_copy)
    if item is None:
      continue
    hidden = load_final_hidden(
      source, dev, norm_w, item["h_idx"], heads.params.model.rms_norm_eps,
    )
    dom    = DISPLAY_NAMES[row["_domain"]]
    mode   = "cot_on" if row.get("thinking", False) else "cot_off"

    with gpu_autocast(dev):
      if measure_latency and dev.type == "cuda":
        t_h = hidden[:1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        heads(t_h, min_match)
        torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
      probs, preds   = predict_item(heads, hidden, item)
      trig_l, len_l  = copygen_loss(heads, hidden, item)

    loss_val = float((trig_l + len_weight * len_l).item())
    trig_val = float(trig_l.item())
    len_val  = float(len_l.item())
    for c in (by_dom[dom], by_think[mode], overall):
      record_rollout(
        c, item, probs, preds, th, min_match, min_copy, cost_ratio,
      )
      record_heads(c, item, probs, preds, th, min_match, min_copy)
      c["rows"]      += 1
      c["loss"]      += loss_val
      c["trig_loss"] += trig_val
      c["len_loss"]  += len_val
    record_length_buckets(
      by_len, item, preds, min_match, min_copy, _bucket_name,
    )

  dom_sum = {}
  for dom in DOMAINS:
    name = DISPLAY_NAMES[dom]
    if name in by_dom:
      dom_sum[name] = summarize_copygen(by_dom[name])
  dom_sum["Overall"] = summarize_copygen(overall)

  len_sum = {
    name: summarize_len_bucket(by_len[name], cost_ratio)
    for name, _, _ in LEN_BUCKETS if name in by_len
  }
  think_sum = {
    k: summarize_copygen(by_think[k])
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
    out["step_latency_ms"] = {
      "count": m,
      "mean":  sum(lat_ms) / m,
      "p50":   lat_ms[m // 2],
      "p95":   lat_ms[int(m * 0.95)],
      "p99":   lat_ms[int(m * 0.99)],
    }
  return out

@torch.no_grad()
def sweep_thresholds(heads, items, norm_w, cost_ratio, thresholds=THRESHOLDS):
  heads.eval()
  cfg            = heads.params.copygen
  min_match      = cfg.min_match
  max_candidates = cfg.max_candidates
  min_copy       = heads.params.spec.min_copy
  dev            = model_device(heads)
  totals         = [Counter() for _ in thresholds]

  for row, source in items:
    item = copygen_labels(row, max_candidates, min_copy)
    if item is None:
      continue
    hidden = load_final_hidden(
      source, dev, norm_w, item["h_idx"], heads.params.model.rms_norm_eps,
    )
    with gpu_autocast(dev):
      probs, preds = predict_item(heads, hidden, item)
    for th, c in zip(thresholds, totals):
      record_rollout(
        c, item, probs, preds, th, min_match, min_copy, cost_ratio,
      )
      record_heads(c, item, probs, preds, th, min_match, min_copy)

  best_p, best_sp, rows = thresholds[0], -math.inf, []
  for th, c in zip(thresholds, totals):
    s = summarize_copygen(c)
    print(format_row(f"p={th:.2f}", s), flush=True)
    rows.append({"threshold": th, **s})
    if s["speedup"] > best_sp:
      best_p, best_sp = th, s["speedup"]
  print(f"best_threshold={best_p:.2f} (speedup={best_sp:.2f}x)", flush=True)
  return best_p, rows

def _print_eval(title, res):
  print(f"=== {title} ===", flush=True)
  for name, s in res["by_domain"].items():
    print(format_row(name, s), flush=True)
  print("--- length head on true copies ---", flush=True)
  for name, s in res["by_len_bucket"].items():
    print(format_len_row(name, s), flush=True)
  if "step_latency_ms" in res:
    lat = res["step_latency_ms"]
    print(
      f"step latency (ms): mean={lat['mean']:.3f} p50={lat['p50']:.3f} "
      f"p95={lat['p95']:.3f} p99={lat['p99']:.3f}",
      flush=True,
    )

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--output", type=Path, default=ROOT / "checkpoints/copygen.pt")
  p.add_argument(
    "--report", type=Path, default=ROOT / "results/train_copygen_report.json",
  )
  p.add_argument("--epochs", type=int, default=5)
  p.add_argument("--patience", type=int, default=2)
  p.add_argument("--grad-accum", type=int, default=16)
  p.add_argument("--workers", type=int, default=8)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--len-weight", type=float, default=1.0)
  p.add_argument("--keep-train-cache", action="store_true")
  p.add_argument("--limit", type=int)
  args = p.parse_args()

  torch.manual_seed(SEED)
  train_rows = load_split_rows(args.dataset, "train", limit=args.limit)
  val_rows   = load_split_rows(args.dataset, "valid", limit=args.limit)
  test_rows  = load_split_rows(args.dataset, "test", limit=args.limit)
  assert train_rows and val_rows and test_rows, "missing dataset splits"

  val_items, d_model, val_nw = build_copygen_cache(
    val_rows, args.model, args.cache, "valid",
  )
  train_items, _, tr_nw = build_copygen_cache(
    train_rows, args.model, args.cache, "train",
  )

  params     = Params(model=Model(hidden_size=d_model))
  cfg        = params.copygen
  min_copy   = params.spec.min_copy
  cost_ratio = params.scheduler.max_seqs * params.spec.verify_cost
  heads      = CopyGenHeads(params, dropout=COPYGEN_DROPOUT).cuda()
  dev        = model_device(heads)
  val_nw_dev = val_nw.to(dev) if val_nw is not None else None
  tr_nw_dev  = tr_nw.to(dev) if tr_nw is not None else None

  steps_ep    = math.ceil(len(train_items) / args.grad_accum)
  total_steps = args.epochs * steps_ep
  opt         = torch.optim.AdamW(heads.parameters(), lr=args.lr)
  sched       = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)
  train_ds    = CopyGenDataset(train_items, cfg.max_candidates, min_copy)

  stats = _dataset_stats(
    {"train": train_rows, "valid": val_rows, "test": test_rows},
    cfg.max_candidates, cfg.min_match, min_copy,
  )
  report = {
    "config": {
      "seed":       SEED,
      "epochs":     args.epochs,
      "patience":   args.patience,
      "grad_accum": args.grad_accum,
      "workers":    args.workers,
      "lr":         args.lr,
      "len_weight": args.len_weight,
      "min_match":  cfg.min_match,
      "min_copy":   min_copy,
      "dropout":    COPYGEN_DROPOUT,
      "cost_ratio": cost_ratio,
    },
    "dataset_stats": stats,
    "train_steps":   [],
    "val_epochs":    [],
  }
  save_report(args.report, report)

  step, best_loss, best_ep, stale = 0, math.inf, 0, 0
  t_start = time.perf_counter()

  def flush(batch, epoch):
    nonlocal step
    items = [it for it in batch if it is not None]
    if not items:
      return
    opt.zero_grad(set_to_none=True)
    tot_t, tot_l = 0.0, 0.0
    for it in items:
      hidden = it["hidden"].to(dev, non_blocking=True)
      if it["kind"] == "layer63":
        hidden = rms_norm(
          hidden, tr_nw_dev.to(dtype=hidden.dtype), params.model.rms_norm_eps,
        )
      with gpu_autocast(dev):
        trig, length = copygen_loss(heads, hidden, it)
        loss         = (trig + args.len_weight * length) / len(items)
      loss.backward()
      tot_t += float(trig.detach().item())
      tot_l += float(length.detach().item())
    torch.nn.utils.clip_grad_norm_(heads.parameters(), GRAD_CLIP)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    step += 1

    t_val    = tot_t / len(items)
    l_val    = tot_l / len(items)
    elapsed  = time.perf_counter() - t_start
    report["train_steps"].append({
      "step": step, "epoch": epoch + 1,
      "trig": round(t_val, 6), "len": round(l_val, 6),
      "lr": lr, "elapsed_s": round(elapsed, 2),
    })
    if step == 1 or step % 20 == 0 or step == total_steps:
      print(
        f"[ep {epoch + 1}/{args.epochs}] step {step}/{total_steps} "
        f"trig={t_val:.4f} len={l_val:.4f} lr={lr:.2e}",
        flush=True,
      )

  for epoch in range(args.epochs):
    ep_t0 = time.perf_counter()
    heads.train()
    gen    = torch.Generator().manual_seed(SEED + epoch)
    loader = DataLoader(
      train_ds, batch_size=None, shuffle=True, generator=gen,
      num_workers=args.workers, pin_memory=dev.type == "cuda",
      prefetch_factor=2 if args.workers else None,
    )
    buf = []
    for item in loader:
      buf.append(item)
      if len(buf) == args.grad_accum:
        flush(buf, epoch)
        buf.clear()
    if buf:
      flush(buf, epoch)

    ep_sec  = time.perf_counter() - ep_t0
    val_res = eval_split(
      _to_bf16_eval(heads), val_items, val_nw_dev, cost_ratio, args.len_weight,
    )
    _print_eval(f"VALID ep {epoch + 1} ({ep_sec:.0f}s)", val_res)
    val_loss = val_res["by_domain"]["Overall"]["loss"]
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(ep_sec, 1), **val_res,
    })

    if val_loss < best_loss:
      best_loss, best_ep, stale = val_loss, epoch + 1, 0
      save_checkpoint(heads, args.output)
    else:
      stale += 1
    save_report(args.report, report)
    if stale >= args.patience:
      print(
        f"early stop at ep {epoch + 1}: best ep={best_ep} "
        f"val_loss={best_loss:.6f}",
        flush=True,
      )
      break

  heads.load_state_dict(
    torch.load(args.output, map_location="cpu", weights_only=True),
  )
  bf16 = _to_bf16_eval(heads)

  print("--- threshold sweep on valid ---", flush=True)
  best_p, sweep_rows = sweep_thresholds(
    bf16, val_items, val_nw_dev, cost_ratio, THRESHOLDS,
  )
  bf16.params.copygen.trigger_threshold = best_p

  if not args.keep_train_cache and args.limit is None:
    clean_copygen_cache(args.cache, args.model, ("train",))

  test_items, _, test_nw = build_copygen_cache(
    test_rows, args.model, args.cache, "test",
  )
  test_nw_dev = test_nw.to(dev) if test_nw is not None else None
  test_res    = eval_split(
    bf16, test_items, test_nw_dev, cost_ratio, args.len_weight,
    measure_latency=True,
  )
  _print_eval(f"TEST (p={best_p:.2f}, BF16)", test_res)

  report["best_epoch"]      = best_ep
  report["best_val_loss"]   = best_loss
  report["threshold_sweep"] = sweep_rows
  report["best_threshold"]  = best_p
  report["test"]            = test_res
  save_report(args.report, report)
  print(f"done! report={args.report}", flush=True)

if __name__ == "__main__":
  main()
