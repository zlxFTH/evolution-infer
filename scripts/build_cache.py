import argparse
from array import array
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch

from evo_infer.params import Model
from train.utils.common import CACHE_DIR, load_jsonl
from train.utils.data import token_ids
from train.utils.features import HiddenExtractor, load_cached

DATASET_DIR = ROOT / "dataset"
SOURCES     = (
  ("copygen", None),
  ("codex", "codex"),
  ("claude", "claude"),
  ("chatgpt", "chatgpt"),
  ("dspark", "dspark"),
)
DOMAINS = (
  "code", "contract", "literature", "codex", "claude", "chatgpt", "dspark",
)
DISPLAY_NAMES = {
  "code":       "copygen/code",
  "contract":   "copygen/contract",
  "literature": "copygen/literature",
  "codex":      "codex",
  "claude":     "claude",
  "chatgpt":    "chatgpt",
  "dspark":     "dspark",
  "Overall":    "Overall",
}

def model_cache_key(model):
  files = [model / "config.json", *sorted(model.glob("*.safetensors"))]
  sig   = [f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files]
  key   = (Model().selected_hidden_layers, sig)
  return sha256(repr(key).encode()).hexdigest()[:16]

def load_split_rows(dataset_dir, split, shard=None, domains=None, limit=None):
  allowed = set(domains) if domains else None
  rows    = []
  for folder, fixed_dom in SOURCES:
    path = dataset_dir / folder / f"{split}.jsonl"
    if not path.is_file():
      continue
    for row in load_jsonl(path):
      dom = row["domain"] if fixed_dom is None else fixed_dom
      if allowed and dom not in allowed:
        continue
      if shard is not None and row.get("shard") != shard:
        continue
      row["_domain"] = dom
      rows.append(row)
      if limit is not None and len(rows) >= limit:
        return rows
  return rows

def cache_subdir_name(split, shard=None):
  if split == "train" and shard is not None:
    return f"train_shard{shard}"
  return split

def clean_cache_dirs(cache_dir, model, subdirs):
  root = cache_dir / model_cache_key(model)
  if (root / ".keep").exists():
    return
  for name in subdirs:
    target = root / name
    if target.exists():
      shutil.rmtree(target)
      print(f"[cache] removed {target}", flush=True)

def build_cache(rows, model, cache_dir, subdir, clean_dirs=()):
  clean_cache_dirs(cache_dir, model, clean_dirs)
  root  = cache_dir / model_cache_key(model) / subdir
  paths = [
    root / (sha256(array("I", token_ids(r)[:-1]).tobytes()).hexdigest() + ".pt")
    for r in rows
  ]
  missing = {p: r for r, p in zip(rows, paths) if not p.exists()}
  free_gb = shutil.disk_usage(cache_dir if cache_dir.exists() else ROOT).free
  free_gb = free_gb / (1024 ** 3)
  print(
    f"[cache:{subdir}] total={len(paths)} cached={len(paths) - len(missing)} "
    f"missing={len(missing)} free_disk={free_gb:.1f}GB",
    flush=True,
  )

  if missing:
    root.mkdir(parents=True, exist_ok=True)
    extractor = HiddenExtractor(model)
    t0, done_toks = time.perf_counter(), 0
    with TemporaryDirectory(dir=cache_dir) as staging:
      for i, (path, row) in enumerate(missing.items(), start=1):
        ids    = token_ids(row)[:-1]
        states = extractor(ids)
        tmp    = Path(staging) / path.name
        torch.save(tuple(h.cpu() for h in states), tmp)
        tmp.replace(path)
        done_toks += len(ids)
        if i == 1 or i % 50 == 0 or i == len(missing):
          elapsed = max(time.perf_counter() - t0, 1e-6)
          eta     = elapsed / i * (len(missing) - i)
          tps     = done_toks / elapsed
          print(
            f"[cache:{subdir}] {i}/{len(missing)} "
            f"({tps:.0f} tok/s, elapsed={elapsed:.0f}s, eta={eta:.0f}s)",
            flush=True,
          )
    del extractor
    torch.cuda.empty_cache()

  d_model = load_cached(paths[0], mmap=True)[0].size(-1) if paths else 0
  return list(zip(rows, paths)), d_model

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--split", required=True, choices=("train", "valid", "test"))
  p.add_argument("--shard", type=int, choices=(0, 1))
  p.add_argument("--domain", action="append", choices=DOMAINS)
  p.add_argument("--clean", action="store_true")
  p.add_argument("--clean-all", action="store_true")
  p.add_argument("--limit", type=int)
  args = p.parse_args()

  if args.clean_all:
    root = args.cache / model_cache_key(args.model)
    if root.exists():
      shutil.rmtree(root)
      print(f"[cache] cleared {root}", flush=True)

  subdir     = cache_subdir_name(args.split, args.shard)
  clean_dirs = ()
  if args.clean:
    if args.split == "train" and args.shard is not None:
      clean_dirs = (f"train_shard{1 - args.shard}",)
    elif args.split == "test":
      clean_dirs = ("train_shard0", "train_shard1")

  rows = load_split_rows(
    args.dataset, args.split, shard=args.shard, domains=args.domain,
    limit=args.limit,
  )
  assert rows, "no rows matched filter"
  build_cache(rows, args.model, args.cache, subdir, clean_dirs=clean_dirs)

if __name__ == "__main__":
  main()
