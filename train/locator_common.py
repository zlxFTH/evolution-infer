import argparse
from array import array
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from itertools import repeat
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, Dataset

from evo_infer.l_locator import HIDDEN_LAYERS
from evo_infer.l_locator.training import candidate_batch_cpu
from .utils import (
  ROOT, load_backbone, load_jsonl, prefill_hidden, save_checkpoint,
)

class HiddenExtractor:
  def __init__(self, model):
    self.backbone = load_backbone(model)
    self.d_model = self.backbone.params.model.hidden_size

  @torch.inference_mode()
  def __call__(self, ids):
    tokens = torch.as_tensor(ids, dtype=torch.long, device="cuda")
    _, selected = prefill_hidden(self.backbone, tokens)
    return selected

def row_turns(row):
  return row["turns"] if "turns" in row else [row]

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def token_ids(row):
  return [
    tok for turn in row_turns(row)
    for key in ("prompt_ids", "cot_ids", "output_ids")
    for tok in turn[key]
  ]

def cache_paths(rows, model, cache):
  files = [model / "config.json", *sorted(model.glob("*.safetensors"))]
  sig = [f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files]
  key = sha256(repr((HIDDEN_LAYERS, sig)).encode()).hexdigest()[:16]
  directory = cache / key
  return [
    directory / (
      sha256(array("I", token_ids(r)[:-1]).tobytes()).hexdigest() + ".pt"
    )
    for r in rows
  ]

def cache_features(rows, model, cache):
  paths = cache_paths(rows, model, cache)
  missing = {p: r for r, p in zip(rows, paths) if not p.exists()}
  print(f"features cached={len(paths) - len(missing)} missing={len(missing)}",
        flush=True)
  if not missing:
    return paths
  extractor = HiddenExtractor(model)
  paths[0].parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=cache) as staging:
    for i, (path, row) in enumerate(missing.items(), start=1):
      states = extractor(token_ids(row)[:-1])
      tmp = Path(staging) / path.name
      torch.save(tuple(h.cpu() for h in states), tmp)
      tmp.replace(path)
      if i == 1 or i % 50 == 0 or i == len(missing):
        print(f"features {i}/{len(missing)}", flush=True)
  return paths

def build_labels(row, rng, count, min_copy):
  tokens, segments = [], []
  early, rest, seen, covered, bounds = [], [], set(), set(), set()
  for turn in row_turns(row):
    for seg, key in enumerate(("prompt", "cot", "output")):
      offset, ids = len(tokens), turn[f"{key}_ids"]
      tokens.extend(ids)
      segments.extend([seg] * len(ids))
      if not seg:
        continue
      for i, l, r in turn.get(f"copy_{key}", ()):
        start, size = offset + i, r - l
        for delta in range(size - min_copy + 1):
          label = (start + delta, l + delta, r)
          if label not in seen:
            seen.add(label)
            (early if delta < min_copy else rest).append(label)
        covered.update(range(start, start + size))
        bounds.add(start + size)

  hard, ordinary = [], []
  for t in range(min_copy, len(tokens)):
    if segments[t] and t not in covered:
      (hard if t in bounds else ordinary).append((t, -1, -1))

  def take(pool, n):
    return rng.sample(pool, min(n, len(pool))) if pool and n > 0 else []

  n_pos = round(count * 0.45)
  n_early = round(count * 0.35)
  n_hard = round(count * 0.35)
  labels = (
    take(early, n_early) + take(rest, n_pos - n_early)
    + take(hard, n_hard) + take(ordinary, count - n_pos - n_hard)
  )
  if len(labels) < count:
    picked = set(labels)
    rem = [a for a in early + rest + hard + ordinary if a not in picked]
    labels += take(rem, count - len(labels))
  return tokens, labels

def positive_labels(labels):
  return [x for x in labels if x[1] >= 0]

def load_hidden(source, ids=None):
  if callable(source):
    return source(ids)
  if isinstance(source, (tuple, list)):
    return source
  hidden = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
  return tuple(h.reshape(-1, h.size(-1)) for h in hidden)

def load_x(locator, source, length, ids=None):
  dev = locator.src_encoder.out_norm.weight.device
  return locator.encode_src([
    h[:length].to(dev, non_blocking=True) for h in load_hidden(source, ids)
  ])

def load_query(locator, source, labels, ids=None):
  dev = locator.src_encoder.out_norm.weight.device
  idx = [t - 1 for t, _, _ in labels]
  return locator.encode_query([
    h[idx].to(dev, non_blocking=True) for h in load_hidden(source, ids)
  ])

def microbatch_size(labels, limit=None):
  return min(limit, len(labels)) if limit and labels else max(len(labels), 1)

def gpu_autocast(device):
  if device.type == "cuda":
    return torch.autocast("cuda", dtype=torch.bfloat16)
  return nullcontext()

def backward_chunks(x, q, labels, n, batch_size, loss_fn):
  totals = Counter()
  if not labels:
    return totals
  split = len(labels) > batch_size
  feats = x.detach().requires_grad_() if split else x
  queries = q.detach().requires_grad_(q.requires_grad) if split else q
  denom = max(n, 1)
  for i in range(0, len(labels), batch_size):
    sl = slice(i, i + batch_size)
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

class LocatorDataset(Dataset):
  def __init__(
    self, items, min_copy, labels_per_row, seed, positive_only=False,
    with_candidates=False,
  ):
    self.items = items
    self.min_copy = min_copy
    self.labels_per_row = labels_per_row
    self.seed = seed
    self.positive_only = positive_only
    self.with_candidates = with_candidates

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, source = self.items[idx]
    rng = random.Random(self.seed + idx)
    tokens, labels = build_labels(
      row, rng, self.labels_per_row, self.min_copy,
    )
    if self.positive_only:
      labels = positive_labels(labels)
    if not labels:
      return None
    last = max(t for t, _, _ in labels)
    if not callable(source):
      source = tuple(h[:last].clone() for h in load_hidden(source))
    p_len = prompt_length(row)
    cands = (
      candidate_batch_cpu(tokens, p_len, labels, self.min_copy)
      if self.with_candidates else None
    )
    return {
      "prompt_len": p_len, "tokens": tokens, "length": last,
      "hidden_source": source, "labels": labels, "candidates": cands,
    }

def print_val_loss(totals):
  n = sum(c["labels"] for c in totals.values())
  val_loss = sum(c["loss"] for c in totals.values()) / n if n else math.inf
  print(f"val_loss={val_loss:.6f}", flush=True)
  return val_loss

def build_parser(default_output):
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  p.add_argument("--validation-data", type=Path)
  p.add_argument("--init", type=Path)
  p.add_argument("--output", type=Path, default=default_output)
  p.add_argument("--cache", type=Path, default=None)
  p.add_argument("--limit", type=int)
  p.add_argument("--epochs", type=int, default=12)
  p.add_argument("--patience", type=int, default=3)
  p.add_argument("--val-size", type=int, default=41)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--labels", type=int, default=100)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=3e-4)
  return p

def prepare_splits(args):
  assert args.patience > 0, "--patience must be positive"
  rows = load_jsonl(args.data, args.limit)
  val_rows = (
    load_jsonl(args.validation_data) if args.validation_data is not None else []
  )
  print(f"rows={len(rows)}", flush=True)
  torch.manual_seed(42)
  if args.validation_data is None:
    random.Random(42).shuffle(rows)
    val_size = min(max(args.val_size, 0), len(rows) - 1)
    val_rows, rows = rows[:val_size], rows[val_size:]
  assert rows, "training set must be nonempty"
  if args.cache is None:
    ext = HiddenExtractor(args.model)
    sources, d_model = repeat(ext), ext.d_model
  else:
    paths = cache_features(rows + val_rows, args.model, args.cache)
    sources, d_model = iter(paths), load_hidden(paths[0])[0].size(-1)
  return list(zip(rows, sources)), list(zip(val_rows, sources)), d_model

def run_training(
  locator, train_items, val_items, args, step_fn, validate_fn,
  positive_only=False, with_candidates=False,
):
  print(f"train={len(train_items)} validation={len(val_items)}", flush=True)
  if args.init is not None:
    locator.load_state_dict(
      torch.load(args.init, map_location="cpu", weights_only=True),
    )
    print(f"initialized from {args.init}", flush=True)
    if val_items:
      validate_fn(locator, val_items, args.labels)

  opt = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  steps = args.epochs * math.ceil(len(train_items) / args.grad_accum)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  dev = locator.src_encoder.out_norm.weight.device
  min_copy = (
    locator.params.spec.min_copy
    if hasattr(locator, "params") else locator.min_copy
  )
  limit = (
    locator.params.r_locator.label_batch_size if hasattr(locator, "params")
    else getattr(locator, "label_batch_size", None)
  )
  workers = args.workers if args.cache is not None else 0
  step, stale, best = 0, 0, math.inf

  def flush(batch):
    nonlocal step
    items = [it for it in batch if it is not None]
    n = sum(len(it["labels"]) for it in items)
    if not n:
      return
    totals = Counter()
    opt.zero_grad(set_to_none=True)
    for it in items:
      tokens, labels, length = it["tokens"], it["labels"], it["length"]
      hidden = load_hidden(it["hidden_source"], tokens[:length])
      with gpu_autocast(dev):
        x = load_x(locator, hidden, length)
        q = load_query(locator, hidden, labels)
        del hidden
        bs = microbatch_size(labels, limit)
        totals.update(step_fn(it, x, q, n, bs))
    torch.nn.utils.clip_grad_norm_(locator.parameters(), 1.0)
    opt.step()
    sched.step()
    step += 1
    if step == 1 or step % 10 == 0 or step == steps:
      vals = torch.stack(list(totals.values())).tolist()
      metrics = " ".join(f"{k}={v:.4f}" for k, v in zip(totals, vals))
      print(f"step {step}/{steps} {metrics}", flush=True)

  for epoch in range(args.epochs):
    locator.train()
    ds = LocatorDataset(
      train_items, min_copy, args.labels, 42 + epoch * 100000,
      positive_only=positive_only, with_candidates=with_candidates,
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
    val_loss = validate_fn(locator, val_items, args.labels)
    if val_loss < best:
      best, stale = val_loss, 0
      save_checkpoint(locator, args.output)
    else:
      stale += 1
      if stale >= args.patience:
        print(f"early stop: best val_loss={best:.6f}", flush=True)
        break

if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  p.add_argument("--cache", type=Path, required=True)
  args = p.parse_args()
  cache_features(load_jsonl(args.data), args.model, args.cache)
