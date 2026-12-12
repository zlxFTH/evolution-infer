import argparse
from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evo_infer.params import Spec
from .common import (
  CACHE_DIR, DATASET_DIR, ROOT, load_backbone, load_jsonl, prefill_hidden,
)

PREFETCH_WORKERS = 4
PREFETCH_FACTOR  = 2

class HiddenExtractor:
  def __init__(self, model):
    self.backbone = load_backbone(model)
    self.d_model  = self.backbone.params.model.hidden_size

  @torch.inference_mode()
  def __call__(self, ids):
    tokens = torch.as_tensor(ids, dtype=torch.long, device="cuda")
    _, selected = prefill_hidden(self.backbone, tokens)
    return selected

def row_turns(row):
  return row["turns"] if "turns" in row else [row]

def token_ids(row):
  return [
    tok for turn in row_turns(row)
    for key in ("prompt_ids", "cot_ids", "output_ids")
    for tok in turn[key]
  ]

def cache_paths(rows, model, cache):
  files = [model / "config.json", *sorted(model.glob("*.safetensors"))]
  sig   = [f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files]
  key   = sha256(repr((Spec().hidden_layers, sig)).encode()).hexdigest()[:16]
  root  = cache / key
  return [
    root / (sha256(array("I", token_ids(r)[:-1]).tobytes()).hexdigest() + ".pt")
    for r in rows
  ]

def cache_features(rows, model, cache):
  paths   = cache_paths(rows, model, cache)
  missing = {p: r for r, p in zip(rows, paths) if not p.exists()}
  print(
    f"features cached={len(paths) - len(missing)} missing={len(missing)}",
    flush=True,
  )
  if not missing:
    return paths

  extractor = HiddenExtractor(model)
  paths[0].parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=cache) as staging:
    for i, (path, row) in enumerate(missing.items(), start=1):
      states = extractor(token_ids(row)[:-1])
      tmp    = Path(staging) / path.name
      torch.save(tuple(h.cpu() for h in states), tmp)
      tmp.replace(path)
      if i == 1 or i % 50 == 0 or i == len(missing):
        print(f"features {i}/{len(missing)}", flush=True)
  return paths

def attach_cache(groups, model, cache):
  flat  = [r for g in groups for r in g]
  paths = cache_features(flat, model, cache)
  out, pos = [], 0
  for g in groups:
    out.append(list(zip(g, paths[pos : pos + len(g)])))
    pos += len(g)
  return out, load_hidden(paths[0])[0].size(-1)

def locator_device(locator):
  return next(locator.parameters()).device

def gpu_autocast(device):
  if device.type == "cuda":
    return torch.autocast("cuda", dtype=torch.bfloat16)
  return nullcontext()

def load_hidden(source, ids=None, mmap=True):
  if callable(source):
    return source(ids)
  if isinstance(source, (tuple, list)):
    return source
  return torch.load(source, map_location="cpu", weights_only=True, mmap=mmap)

def prefetch_items(items, workers=PREFETCH_WORKERS):
  if workers <= 1:
    yield from items
    return

  it    = iter(items)
  limit = workers * PREFETCH_FACTOR
  queue = deque()

  def enqueue(pool):
    pair = next(it, None)
    if pair is None:
      return False
    row, source = pair
    if isinstance(source, (str, Path)):
      fut = pool.submit(load_hidden, source, None, False)
      queue.append((row, fut, True))
    else:
      queue.append((row, source, False))
    return True

  with ThreadPoolExecutor(max_workers=workers) as pool:
    for _ in range(limit):
      if not enqueue(pool):
        break
    try:
      while queue:
        row, value, is_fut = queue.popleft()
        enqueue(pool)
        yield row, (value.result() if is_fut else value)
    finally:
      for _, value, is_fut in queue:
        if is_fut:
          value.cancel()

def encode_inputs(locator, source, tokens, labels):
  dev    = locator_device(locator)
  last   = max(t for t, _, _ in labels)
  hidden = load_hidden(source, tokens[:last])
  q_idx  = [t - 1 for t, _, _ in labels]
  with gpu_autocast(dev):
    x = locator.encode_src([
      h[:last].to(dev, non_blocking=True) for h in hidden
    ])
    q = locator.encode_query([
      h[q_idx].to(dev, non_blocking=True) for h in hidden
    ])
  return x, q

if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--data", type=Path, default=DATASET_DIR / "train.jsonl")
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  args = p.parse_args()
  cache_features(load_jsonl(args.data), args.model, args.cache)
