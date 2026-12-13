import argparse
from collections import Counter
import copy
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

from evo_infer.params import Model, Params
from evo_infer.r_locator import RLocator
from scripts.build_cache import (
  DATASET_DIR, build_cache, clean_cache_dirs, load_split_rows,
)
from scripts.train_r_locator import (
  LEN_BUCKETS, _print_eval, _save_report, eval_split,
)
from train.r_locator.eval import THRESHOLDS, sweep_thresholds
from train.r_locator.train import make_r_item
from train.utils.common import CACHE_DIR, SEED, save_checkpoint
from train.utils.data import LocatorDataset
from train.utils.features import encode_inputs, locator_device
from train.utils.runner import GRAD_CLIP, backward_chunks

def neg_focus_loss(locator, x, labels, q):
  min_copy = locator.params.spec.min_copy
  total    = x.new_zeros((), dtype=torch.float32)

  for i, (t, l, r) in enumerate(labels):
    end = min(r + 1, t)
    if end - l <= min_copy:
      continue
    s       = locator.forward_scores(x, l, end, q[i : i + 1])[min_copy :]
    targets = torch.zeros_like(s)
    if r < t:
      targets[-1] = 1.0
    bce   = F.binary_cross_entropy_with_logits(s, targets, reduction="none")
    p     = s.detach().float().sigmoid()
    w     = torch.where(targets.bool(), 1.0, 1.0 + p)
    total = total + (bce * w).sum()
  return total

def backward_ft(loss_fn, locator, x, labels, n, bs, q):
  return backward_chunks(
    x, q, labels, n, bs,
    lambda f, y, qc, _: {"end": loss_fn(locator, f, y, qc)},
  )

def _oracle_pct(s, c):
  t = s["true"]
  return s["speedup"] / (t / (1.0 + c * (t - 1.0))) * 100.0

def eval_valid(locator, val_items, title):
  p    = locator.params
  c    = p.scheduler.max_seqs * p.spec.verify_cost
  bf16 = RLocator(copy.deepcopy(locator.params)).cuda().bfloat16().eval()
  bf16.load_state_dict(locator.state_dict())

  print(f"--- {title}: threshold sweep on valid ---", flush=True)
  best_p, sweep_rows = sweep_thresholds(bf16, val_items, c, THRESHOLDS)
  bf16.params.r_locator.stop_threshold = best_p

  res = eval_split(bf16, val_items, c)
  _print_eval(f"{title} VALID (p={best_p:.2f})", res)
  return {"best_threshold": best_p, "threshold_sweep": sweep_rows, **res}

def _print_delta(title, base, cur, c):
  print(f"=== DELTA vs BASELINE ({title}, c={c}) ===", flush=True)
  groups = (
    ("by_len_bucket", [name for name, _, _ in LEN_BUCKETS]),
    ("by_domain",     list(base["by_domain"].keys())),
  )
  for sec, keys in groups:
    for k in keys:
      if k not in base[sec] or k not in cur[sec]:
        continue
      b, n   = base[sec][k], cur[sec][k]
      bo, no = _oracle_pct(b, c), _oracle_pct(n, c)
      bs     = 1.0 - b["exact"] - b["long"]
      ns     = 1.0 - n["exact"] - n["long"]
      print(
        f"{k:<18s} oracle={bo:5.1f}%->{no:5.1f}% ({no - bo:+5.1f}%) "
        f"sp={b['speedup']:5.2f}x->{n['speedup']:5.2f}x "
        f"exact={b['exact']:.3f}->{n['exact']:.3f} "
        f"short={bs:.3f}->{ns:.3f}",
        flush=True,
      )

def run_finetune(loss_fn, default_output, default_report, default_epochs):
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--init", type=Path, default=ROOT / "checkpoints/r_locator.pt")
  p.add_argument("--output", type=Path, default=default_output)
  p.add_argument("--report", type=Path, default=default_report)
  p.add_argument("--epochs", type=int, default=default_epochs)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=5e-5)
  p.add_argument("--weight-decay", type=float, default=0.05)
  p.add_argument("--limit", type=int)
  args = p.parse_args()

  assert args.init.is_file(), f"missing base checkpoint: {args.init}"
  assert args.init.resolve() != args.output.resolve()

  torch.manual_seed(SEED)
  train0   = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1   = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)
  assert train0 and train1, "run scripts/dataset/partition_dataset.py first"

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  params  = Params(model=Model(hidden_size=d_model))
  locator = RLocator(params).cuda()
  locator.load_state_dict(
    torch.load(args.init, map_location="cpu", weights_only=True),
  )

  dev         = locator_device(locator)
  min_copy    = params.spec.min_copy
  cost_ratio  = params.scheduler.max_seqs * params.spec.verify_cost
  batch_limit = params.r_locator.label_batch_size
  make_item   = make_r_item(min_copy)
  shards      = (train0, train1)
  steps_ep    = (
    math.ceil(len(train0) / args.grad_accum)
    + math.ceil(len(train1) / args.grad_accum)
  )
  total_steps = args.epochs * steps_ep

  opt   = torch.optim.AdamW(
    locator.parameters(), lr=args.lr, weight_decay=args.weight_decay,
  )
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

  base_val = eval_valid(locator, val_items, "BASELINE")
  best_sp  = base_val["by_domain"]["Overall"]["speedup"]
  best_ep  = 0

  report = {
    "config": {
      "seed":         SEED,
      "init":         str(args.init),
      "output":       str(args.output),
      "epochs":       args.epochs,
      "grad_accum":   args.grad_accum,
      "workers":      args.workers,
      "lr":           args.lr,
      "weight_decay": args.weight_decay,
      "cost_ratio":   cost_ratio,
    },
    "baseline_valid": base_val,
    "train_steps":    [],
    "val_epochs":     [],
    "best_epoch":     0,
    "best_speedup":   best_sp,
  }
  _save_report(args.report, report)

  step, t_start = 0, time.perf_counter()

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
      totals.update(backward_ft(loss_fn, locator, x, labels, n, bs, q))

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

    ep_sec  = time.perf_counter() - ep_t0
    val_res = eval_valid(locator, val_items, f"FT_EP{epoch + 1}")
    _print_delta(f"ep {epoch + 1}", base_val, val_res, cost_ratio)
    sp = val_res["by_domain"]["Overall"]["speedup"]
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(ep_sec, 1), **val_res,
    })
    if sp > best_sp:
      best_sp, best_ep = sp, epoch + 1
      save_checkpoint(locator, args.output)
    report["best_epoch"]   = best_ep
    report["best_speedup"] = best_sp
    _save_report(args.report, report)

  clean_cache_dirs(args.cache, args.model, ("train_shard0", "train_shard1"))
  print(
    f"done! best_epoch={best_ep} speedup={best_sp:.2f}x "
    f"(baseline={base_val['by_domain']['Overall']['speedup']:.2f}x) "
    f"report={args.report}",
    flush=True,
  )

def main():
  run_finetune(
    neg_focus_loss,
    ROOT / "checkpoints/r_locator_ft_v1.pt",
    ROOT / "results/finetune_r_locator_v1_report.json",
    2,
  )

if __name__ == "__main__":
  main()
