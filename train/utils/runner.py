import argparse
from collections import Counter
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .common import CACHE_DIR, DATASET_DIR, ROOT, SEED, save_checkpoint
from .data import LocatorDataset
from .features import encode_inputs, gpu_autocast, locator_device

GRAD_CLIP = 1.0

def backward_chunks(x, q, labels, n, batch_size, loss_fn):
  totals = Counter()
  if not labels:
    return totals

  # 分块反传后再把累积梯度合回 x / q，避免重复跑编码器
  split   = len(labels) > batch_size
  feats   = x.detach().requires_grad_() if split else x
  queries = q.detach().requires_grad_(q.requires_grad) if split else q
  denom   = max(n, 1)

  for i in range(0, len(labels), batch_size):
    sl = slice(i, i + batch_size)
    with gpu_autocast(x.device):
      scaled = {
        k: v / denom
        for k, v in loss_fn(feats, labels[sl], queries[sl], sl).items()
      }
      total = sum(scaled.values())
    if not total.requires_grad:
      continue
    total.backward()
    totals.update({k: v.detach() for k, v in scaled.items()})

  if split and feats.grad is not None:
    if queries.grad is not None:
      torch.autograd.backward((x, q), (feats.grad, queries.grad))
    else:
      x.backward(feats.grad)
  return totals

def print_val_loss(totals):
  n        = sum(c["labels"] for c in totals.values())
  val_loss = sum(c["loss"] for c in totals.values()) / n if n else math.inf
  print(f"val_loss={val_loss:.6f}", flush=True)
  return val_loss

def build_parser(default_output):
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--data", type=Path, default=DATASET_DIR / "train.jsonl")
  p.add_argument(
    "--validation-data", type=Path, default=DATASET_DIR / "valid.jsonl",
  )
  p.add_argument("--init", type=Path)
  p.add_argument("--output", type=Path, default=default_output)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--limit", type=int)
  p.add_argument("--epochs", type=int, default=12)
  p.add_argument("--patience", type=int, default=3)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=3e-4)
  return p

def run_training(
  locator, train_items, val_items, args, make_item, step_fn, validate_fn,
  batch_limit=None,
):
  print(f"train={len(train_items)} validation={len(val_items)}", flush=True)
  if args.init is not None:
    locator.load_state_dict(
      torch.load(args.init, map_location="cpu", weights_only=True),
    )
    print(f"initialized from {args.init}", flush=True)
    if val_items:
      validate_fn(locator, val_items)

  opt     = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  steps   = args.epochs * math.ceil(len(train_items) / args.grad_accum)
  sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  dev     = locator_device(locator)
  workers = args.workers
  step, stale, best = 0, 0, math.inf

  def flush(batch):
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
      bs     = min(batch_limit, len(labels)) if batch_limit else len(labels)
      totals.update(step_fn(it, x, q, n, bs))

    if not totals:
      return
    torch.nn.utils.clip_grad_norm_(locator.parameters(), GRAD_CLIP)
    opt.step()
    sched.step()
    step += 1
    if step == 1 or step % 10 == 0 or step == steps:
      vals    = torch.stack(list(totals.values())).tolist()
      metrics = " ".join(f"{k}={v:.4f}" for k, v in zip(totals, vals))
      print(f"step {step}/{steps} {metrics}", flush=True)

  for epoch in range(args.epochs):
    locator.train()
    ds = LocatorDataset(
      train_items, make_item, SEED + epoch * len(train_items),
    )
    loader = DataLoader(
      ds, batch_size=None, shuffle=True, num_workers=workers,
      pin_memory=dev.type == "cuda", prefetch_factor=2 if workers else None,
    )
    buf = []
    for item in loader:
      buf.append(item)
      if len(buf) == args.grad_accum:
        flush(buf)
        buf.clear()
    if buf:
      flush(buf)

    print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
    if not val_items:
      save_checkpoint(locator, args.output)
      continue
    val_loss = validate_fn(locator, val_items)
    if val_loss < best:
      best, stale = val_loss, 0
      save_checkpoint(locator, args.output)
    else:
      stale += 1
      if stale >= args.patience:
        print(f"early stop: best val_loss={best:.6f}", flush=True)
        break
