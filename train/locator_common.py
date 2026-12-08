import argparse
import json
import math
import random
from array import array
from contextlib import nullcontext
from hashlib import sha256
from itertools import islice, repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from evo_infer.l_locator import HIDDEN_LAYERS
from .utils import ROOT, load_backbone, save_checkpoint

class HiddenExtractor:
  def __init__(self, model):
    self.backbone = load_backbone(model)
    self.d_model = self.backbone.params.model.hidden_size

  @torch.inference_mode()
  def __call__(self, ids):
    tokens = torch.as_tensor(ids, dtype=torch.long, device='cuda')
    positions = torch.arange(tokens.numel(), device='cuda')
    _, selected = self.backbone.model(
      positions, tokens, None, HIDDEN_LAYERS, None,
    )
    return selected

def token_ids(row):
  turns = row["turns"] if "turns" in row else [row]
  return [
    token for turn in turns for key in ("prompt_ids", "cot_ids", "output_ids")
    for token in turn[key]
  ]

def cache_paths(rows, model, cache):
  weights = [model / "config.json", *sorted(model.glob("*.safetensors"))]
  signature = []
  for file in weights:
    stat = file.stat()
    signature.append(f"{file.name}:{stat.st_size}:{stat.st_mtime_ns}")
  key = sha256(repr((HIDDEN_LAYERS, signature)).encode()).hexdigest()[:16]
  directory = cache / key
  paths = []
  for row in rows:
    digest = sha256(array("I", token_ids(row)[:-1]).tobytes()).hexdigest()
    paths.append(directory / f"{digest}.pt")
  return paths

def cache_features(rows, model, cache):
  paths = cache_paths(rows, model, cache)
  missing = {}
  for row, path in zip(rows, paths):
    if not path.exists():
      missing[path] = row
  print(
    f"features cached={len(paths) - len(missing)} missing={len(missing)}",
    flush=True,
  )
  if not missing:
    return paths

  extractor = HiddenExtractor(model)
  cache.mkdir(parents=True, exist_ok=True)
  paths[0].parent.mkdir(exist_ok=True)
  with TemporaryDirectory(dir=cache) as staging:
    for i, (path, row) in enumerate(missing.items(), start=1):
      states = extractor(token_ids(row)[:-1])
      tmp = Path(staging) / path.name
      torch.save(tuple(hidden.cpu() for hidden in states), tmp)
      del states
      tmp.replace(path)
      if i == 1 or i % 50 == 0 or i == len(missing):
        print(f"features {i}/{len(missing)}", flush=True)
  return paths

def row_turns(row):
  return row["turns"] if "turns" in row else [row]

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def sample_anchors(row, rng, count, min_copy):
  tokens, segments = [], []
  early, rest, seen = [], [], set()
  covered, boundaries = set(), set()
  for turn in row_turns(row):
    for seg, key in enumerate(("prompt", "cot", "output")):
      offset = len(tokens)
      ids = turn[f"{key}_ids"]
      tokens.extend(ids)
      segments.extend([seg] * len(ids))
      if not seg:
        continue
      # Only the target position is local; source offsets are already global.
      for i, left, right in turn.get(f"copy_{key}", ()):
        start, size = offset + i, right - left
        for delta in range(size - min_copy + 1):
          anchor = (start + delta, left + delta, right)
          if anchor not in seen:
            seen.add(anchor)
            (early if delta < min_copy else rest).append(anchor)
        covered.update(range(start, start + size))
        boundaries.add(start + size)

  hard, ordinary = [], []
  for t in range(min_copy, len(tokens)):
    if segments[t] and t not in covered:
      (hard if t in boundaries else ordinary).append((t, -1, -1))

  def take(pool, n):
    return rng.sample(pool, min(n, len(pool))) if pool and n > 0 else []

  n_pos = round(count * 0.45)
  n_early = round(count * 0.35)
  n_rest = n_pos - n_early
  n_hard = round(count * 0.35)
  n_ordinary = count - n_pos - n_hard
  anchors = (
    take(early, n_early) + take(rest, n_rest)
    + take(hard, n_hard) + take(ordinary, n_ordinary)
  )
  if len(anchors) < count:
    picked = set(anchors)
    remaining = [a for a in early + rest + hard + ordinary if a not in picked]
    anchors += take(remaining, count - len(anchors))
  return tokens, anchors

def positive_anchors(anchors):
  return [anchor for anchor in anchors if anchor[1] >= 0]

def load_hidden(source, ids=None):
  if callable(source):
    return source(ids)
  if isinstance(source, (tuple, list)):
    return source
  hidden = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
  return tuple(h.reshape(-1, h.size(-1)) for h in hidden)

def load_x(locator, source, length, ids=None):
  device = locator.out_norm.weight.device
  hidden = [
    h[:length].to(device, non_blocking=True)
    for h in load_hidden(source, ids)
  ]
  return locator(hidden)

def load_query(locator, source, anchors, ids=None):
  # Backends without a dedicated query encoder reuse x as the query.
  if not getattr(locator, "use_query_encoder", False):
    return None
  device = locator.out_norm.weight.device
  idx = [t - 1 for t, _, _ in anchors]
  hidden = [
    h[idx].to(device, non_blocking=True) for h in load_hidden(source, ids)
  ]
  return locator.encode_query(hidden)

def microbatch_size(anchors, limit=None):
  if not len(anchors):
    return 1
  return min(limit, len(anchors)) if limit else len(anchors)

def gpu_autocast(device):
  if device.type == "cuda":
    return torch.autocast("cuda", dtype=torch.bfloat16)
  return nullcontext()

def build_parser(default_output):
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  parser.add_argument("--validation-data", type=Path)
  parser.add_argument("--init", type=Path)
  parser.add_argument("--output", type=Path, default=default_output)
  parser.add_argument(
    "--cache", type=Path, default=None, help="Opt into disk-cached features.",
  )
  parser.add_argument("--limit", type=int)
  parser.add_argument("--epochs", type=int, default=12)
  parser.add_argument("--patience", type=int, default=3)
  parser.add_argument("--val-size", type=int, default=41)
  parser.add_argument("--grad-accum", type=int, default=8)
  parser.add_argument("--anchors", type=int, default=100)
  parser.add_argument(
    "--workers", type=int, default=12, help="Workers for disk-cached features.",
  )
  parser.add_argument("--lr", type=float, default=3e-4)
  return parser

def prepare_splits(args):
  assert args.patience > 0, "--patience must be positive"
  with args.data.open(encoding="utf-8") as stream:
    rows = list(islice(map(json.loads, stream), args.limit))
  val_rows = []
  if args.validation_data is not None:
    with args.validation_data.open(encoding="utf-8") as stream:
      val_rows = list(map(json.loads, stream))
  print(f"rows={len(rows)}", flush=True)
  torch.manual_seed(42)
  rng = random.Random(42)
  if args.validation_data is None:
    rng.shuffle(rows)
    val_size = min(max(args.val_size, 0), len(rows) - 1)
    val_rows, rows = rows[:val_size], rows[val_size:]
  assert rows, "training set must be nonempty"
  if args.cache is None:
    extractor = HiddenExtractor(args.model)
    sources = repeat(extractor)
    d_model = extractor.d_model
  else:
    paths = cache_features(rows + val_rows, args.model, args.cache)
    sources = iter(paths)
    d_model = load_hidden(paths[0])[0].size(-1)
  return list(zip(rows, sources)), list(zip(val_rows, sources)), d_model

def run_training(
  locator, train_items, val_items, args, output, make_dataset, flush_fn,
  validate_fn,
):
  print(f"train={len(train_items)} validation={len(val_items)}", flush=True)
  if args.init is not None:
    state = torch.load(args.init, map_location="cpu", weights_only=True)
    locator.load_state_dict(state)
    print(f"initialized from {args.init}", flush=True)
    if val_items:
      validate_fn(locator, val_items, args.anchors)

  optimizer = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  steps = args.epochs * math.ceil(len(train_items) / args.grad_accum)
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
  output.parent.mkdir(parents=True, exist_ok=True)
  stale_epochs = 0
  best_val_loss = math.inf
  device = locator.out_norm.weight.device
  workers = args.workers if args.cache is not None else 0
  flush = flush_fn(locator, args, optimizer, schedule, steps)
  for epoch in range(args.epochs):
    locator.train()
    loader = DataLoader(
      make_dataset(epoch), batch_size=None, shuffle=True, num_workers=workers,
      pin_memory=device.type == "cuda",
      prefetch_factor=2 if workers else None,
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
    if val_items:
      val_loss = validate_fn(locator, val_items, args.anchors)
      if val_loss < best_val_loss:
        best_val_loss, stale_epochs = val_loss, 0
        save_checkpoint(locator, output)
      else:
        stale_epochs += 1
        if stale_epochs >= args.patience:
          print(f"early stop: best val_loss={best_val_loss:.6f}", flush=True)
          break
    else:
      save_checkpoint(locator, output)

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  parser.add_argument("--cache", type=Path, required=True)
  args = parser.parse_args()
  with args.data.open() as stream:
    rows = list(map(json.loads, stream))
  cache_features(rows, args.model, args.cache)
