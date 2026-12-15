import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from safetensors import safe_open
import torch

from evo_infer.ops.norm import rms_norm
from evo_infer.params import Model
from scripts.build_cache import (
  DATASET_DIR, DOMAINS, load_split_rows, model_cache_key,
)
from train.utils.common import CACHE_DIR, load_backbone, prefill_hidden
from train.utils.data import token_ids

SAVE_WORKERS  = 2
MAX_IN_FLIGHT = 4

def copygen_cache_key(model):
  files = [model / "config.json", *sorted(model.glob("*.safetensors"))]
  sig   = [f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files]
  return "copygen_" + sha256(repr(sig).encode()).hexdigest()[:16]

def load_norm_weight(model):
  targets = ("model.norm.weight", "model.language_model.norm.weight")
  for path in sorted(model.glob("*.safetensors")):
    with safe_open(str(path), framework="pt", device="cpu") as f:
      keys = set(f.keys())
      for name in targets:
        if name in keys:
          return f.get_tensor(name)
  raise KeyError(f"missing final norm weight in {model}")

def load_final_hidden(source, device, norm_weight, h_idx, eps):
  if torch.is_tensor(source):
    h = source[h_idx] if h_idx is not None else source
    return h.to(device, non_blocking=True)
  if isinstance(source, tuple):
    kind, path = source
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    h   = raw[-1] if kind == "layer63" else raw
    if h_idx is not None:
      h = h[h_idx]
    h = h.to(device, non_blocking=True)
    if kind == "layer63":
      w = norm_weight.to(device=device, dtype=h.dtype)
      return rms_norm(h, w, eps)
    return h
  raw = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
  h   = raw[h_idx] if h_idx is not None else raw
  return h.to(device, non_blocking=True)

def clean_copygen_cache(cache_dir, model, subdirs):
  root = cache_dir / copygen_cache_key(model)
  for name in subdirs:
    target = root / name
    if target.exists():
      shutil.rmtree(target)
      print(f"[copygen_cache] removed {target}", flush=True)

def _save_tensor(tensor, tmp, dst):
  torch.save(tensor, tmp)
  tmp.replace(dst)

def build_copygen_cache(rows, model, cache_dir, subdir, clean_dirs=()):
  clean_copygen_cache(cache_dir, model, clean_dirs)
  cg_root   = cache_dir / copygen_cache_key(model) / subdir
  four_root = cache_dir / model_cache_key(model) / subdir

  sources, missing = [], {}
  num_direct, num_reused = 0, 0
  for row in rows:
    digest    = sha256(array("I", token_ids(row)[:-1]).tobytes()).hexdigest()
    fname     = f"{digest}.pt"
    cg_path   = cg_root / fname
    four_path = four_root / fname
    if cg_path.exists():
      sources.append(("final", cg_path))
      num_direct += 1
    elif four_path.exists():
      sources.append(("layer63", four_path))
      num_reused += 1
    else:
      sources.append(("final", cg_path))
      missing[cg_path] = row

  free_gb = shutil.disk_usage(cache_dir if cache_dir.exists() else ROOT).free
  free_gb = free_gb / (1024 ** 3)
  print(
    f"[copygen_cache:{subdir}] total={len(rows)} cached={num_direct} "
    f"reused_4layer={num_reused} missing={len(missing)} free={free_gb:.1f}GB",
    flush=True,
  )

  if missing:
    cg_root.mkdir(parents=True, exist_ok=True)
    backbone      = load_backbone(model, device="cuda")
    t0, done_toks = time.perf_counter(), 0
    with (
      TemporaryDirectory(dir=cache_dir) as staging,
      ThreadPoolExecutor(max_workers=SAVE_WORKERS) as pool,
    ):
      pending = []
      for i, (path, row) in enumerate(missing.items(), start=1):
        ids    = token_ids(row)[:-1]
        tokens = torch.as_tensor(ids, dtype=torch.long, device="cuda")
        with torch.inference_mode():
          final_h, _ = prefill_hidden(backbone, tokens)
        cpu_h = final_h.cpu()
        tmp   = Path(staging) / path.name
        pending.append(pool.submit(_save_tensor, cpu_h, tmp, path))
        if len(pending) >= MAX_IN_FLIGHT:
          pending.pop(0).result()
        done_toks += len(ids)
        if i == 1 or i % 50 == 0 or i == len(missing):
          elapsed = max(time.perf_counter() - t0, 1e-6)
          eta     = elapsed / i * (len(missing) - i)
          tps     = done_toks / elapsed
          print(
            f"[copygen_cache:{subdir}] {i}/{len(missing)} "
            f"({tps:.0f} tok/s, elapsed={elapsed:.0f}s, eta={eta:.0f}s)",
            flush=True,
          )
      for fut in pending:
        fut.result()
    del backbone
    torch.cuda.empty_cache()

  norm_w  = load_norm_weight(model) if num_reused else None
  d_model = (
    load_final_hidden(
      sources[0], torch.device("cpu"), norm_w, None, Model().rms_norm_eps,
    ).size(-1)
    if sources else 0
  )
  return list(zip(rows, sources)), d_model, norm_w

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--split", required=True, choices=("train", "valid", "test"))
  p.add_argument("--domain", action="append", choices=DOMAINS)
  p.add_argument("--clean", action="store_true")
  p.add_argument("--clean-all", action="store_true")
  p.add_argument("--limit", type=int)
  args = p.parse_args()

  if args.clean_all:
    root = args.cache / copygen_cache_key(args.model)
    if root.exists():
      shutil.rmtree(root)
      print(f"[copygen_cache] cleared {root}", flush=True)

  if args.clean:
    clean_copygen_cache(args.cache, args.model, (args.split,))
    return

  rows = load_split_rows(
    args.dataset, args.split, domains=args.domain, limit=args.limit,
  )
  assert rows, "no rows matched filter"
  build_copygen_cache(rows, args.model, args.cache, args.split)

if __name__ == "__main__":
  main()
