import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch

from scripts.build_cache import (
  DATASET_DIR, cache_subdir_name, load_split_rows, model_cache_key,
)
from train.utils.common import CACHE_DIR
from train.utils.data import token_ids
from train.utils.features import HiddenExtractor

DEFAULT_FS_ROOT  = Path("/root/autodl-fs/evolution-infer")
DEFAULT_SHM_ROOT = Path("/dev/shm/evo_cache")
DEFAULT_WORKERS  = 8
MIN_FREE_GB      = 35.0
COPY_CHUNK       = 8 * 1024 * 1024

def _free_gb(path):
  target = path
  while not target.exists() and target != target.parent:
    target = target.parent
  return shutil.disk_usage(target).free / (1024 ** 3)

def _all_files(root):
  return sorted(
    p for p in root.rglob("*")
    if p.is_file() and not p.is_symlink() and not p.name.endswith(".tmp")
  )

def _copy_file(src, dst):
  st = src.stat()
  if dst.is_file() and not dst.is_symlink():
    dst_st = dst.stat()
    if dst_st.st_size == st.st_size and dst_st.st_mtime_ns == st.st_mtime_ns:
      return 0, False
  dst.parent.mkdir(parents=True, exist_ok=True)
  tmp = dst.with_name(dst.name + ".tmp")
  with src.open("rb") as fin, tmp.open("wb") as fout:
    while True:
      buf = fin.read(COPY_CHUNK)
      if not buf:
        break
      fout.write(buf)
    fout.flush()
    os.fsync(fout.fileno())
  os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
  os.replace(tmp, dst)
  return st.st_size, True

def _copy_dir(src, dst, workers, label):
  files = _all_files(src)
  if not files:
    dst.mkdir(parents=True, exist_ok=True)
    return
  total_bytes = sum(p.stat().st_size for p in files)
  t0, copied_bytes, done = time.perf_counter(), 0, 0
  step = max(1, min(50, len(files) // 10 or 1))
  print(
    f"[{label}] copying {len(files)} files "
    f"({total_bytes / (1024 ** 3):.1f} GiB) -> {dst}",
    flush=True,
  )
  with ThreadPoolExecutor(max_workers=workers) as pool:
    futs = {
      pool.submit(_copy_file, f, dst / f.relative_to(src)): f for f in files
    }
    for fut in as_completed(futs):
      nbytes, _ = fut.result()
      copied_bytes += nbytes
      done += 1
      if done == 1 or done % step == 0 or done == len(files):
        dt = max(time.perf_counter() - t0, 1e-6)
        mb_s = copied_bytes / (1024 ** 2) / dt
        print(
          f"[{label}] {done}/{len(files)} "
          f"({copied_bytes / (1024 ** 3):.1f} GiB written, {mb_s:.1f} MiB/s)",
          flush=True,
        )

def _verify_dir(src, dst):
  files = _all_files(src)
  for f in files:
    other = dst / f.relative_to(src)
    assert other.is_file(), f"missing target: {other}"
    st1, st2 = f.stat(), other.stat()
    assert st1.st_size == st2.st_size, f"size mismatch: {other}"
    assert st1.st_mtime_ns == st2.st_mtime_ns, f"mtime mismatch: {other}"

def _migrate_dir(src, dst, workers, label):
  if src.is_symlink():
    assert src.resolve() == dst.resolve() and dst.is_dir(), (
      f"unexpected symlink {src} -> {src.resolve()}"
    )
    print(f"[{label}] already linked -> {dst}", flush=True)
    return
  if not src.exists():
    print(f"[{label}] missing {src}, skip", flush=True)
    return
  _copy_dir(src, dst, workers, label)
  _verify_dir(src, dst)
  old = src.with_name(src.name + ".old")
  if old.exists():
    shutil.rmtree(old)
  src.rename(old)
  src.symlink_to(dst)
  shutil.rmtree(old)
  print(f"[{label}] switched {src} -> {dst}", flush=True)

def _restore_dir(link, workers, label):
  if not link.is_symlink():
    print(f"[{label}] already local dir: {link}", flush=True)
    return
  target = link.resolve()
  assert target.is_dir(), f"broken symlink target: {target}"
  tmp = link.with_name(link.name + ".restore")
  if tmp.exists():
    shutil.rmtree(tmp)
  _copy_dir(target, tmp, workers, label)
  _verify_dir(target, tmp)
  link.unlink()
  tmp.rename(link)
  print(f"[{label}] restored local dir: {link}", flush=True)

def _expected_paths(root, rows):
  return [
    root / (sha256(array("I", token_ids(r)[:-1]).tobytes()).hexdigest() + ".pt")
    for r in rows
  ]

def _cleanup_broken_links(subdir):
  if not subdir.is_dir():
    return 0
  removed = 0
  for p in subdir.iterdir():
    if p.is_symlink() and not p.exists():
      p.unlink()
      removed += 1
  return removed

def cmd_status(args):
  key = model_cache_key(args.model)
  cache_root = args.cache / key
  print(f"cache_key: {key}", flush=True)
  for name, p in (
    ("local", args.cache), ("fs", args.fs_root), ("shm", args.shm_root),
  ):
    print(f"free[{name:<5s}] = {_free_gb(p):6.1f} GiB ({p})", flush=True)
  keep = (cache_root / ".keep").exists()
  print(f"keep_marker: {keep}", flush=True)
  for label, p in (
    ("model", ROOT / "model"),
    ("data", ROOT / "data"),
    ("valid", cache_root / "valid"),
  ):
    kind = f"symlink -> {p.resolve()}" if p.is_symlink() else (
      "dir" if p.is_dir() else "missing"
    )
    print(f"  {label:<8s}: {kind}", flush=True)
  splits = (("valid", None), ("train", 0), ("train", 1), ("test", None))
  for split, shard in splits:
    sub = cache_root / cache_subdir_name(split, shard)
    rows = load_split_rows(args.dataset, split, shard=shard)
    if not sub.exists():
      print(f"  {sub.name:<12s}: 0/{len(rows)} (missing)", flush=True)
      continue
    paths = _expected_paths(sub, rows)
    present = sum(1 for p in paths if p.exists())
    shm_n = sum(1 for p in paths if p.is_symlink() and p.exists())
    broken = sum(1 for p in paths if p.is_symlink() and not p.exists())
    print(
      f"  {sub.name:<12s}: {present}/{len(rows)} "
      f"(shm={shm_n}, broken={broken})",
      flush=True,
    )

def cmd_setup(args):
  assert args.fs_root.parent.exists(), f"missing mount: {args.fs_root.parent}"
  key = model_cache_key(args.model)
  cache_root = args.cache / key
  cache_root.mkdir(parents=True, exist_ok=True)

  test_dir = cache_root / "test"
  if test_dir.is_dir() and not test_dir.is_symlink():
    shutil.rmtree(test_dir)
    print(f"[setup] removed temp test cache: {test_dir}", flush=True)

  _migrate_dir(ROOT / "model", args.fs_root / "model", args.workers, "model")
  assert model_cache_key(args.model) == key, "model_cache_key changed!"
  _migrate_dir(ROOT / "data", args.fs_root / "data", args.workers, "data")
  _migrate_dir(
    cache_root / "valid", args.fs_root / "cache" / key / "valid",
    args.workers, "valid",
  )

  (cache_root / ".keep").touch()
  print(f"[setup] enabled keep marker: {cache_root / '.keep'}", flush=True)
  cmd_status(args)

def cmd_prefetch(args):
  key = model_cache_key(args.model)
  cache_root = args.cache / key
  cache_root.mkdir(parents=True, exist_ok=True)
  (cache_root / ".keep").touch()

  targets = (
    [("valid", None), ("train", 0), ("train", 1)]
    if not args.only
    else [
      ("valid", None) if x == "valid" else ("train", int(x[-1]))
      for x in args.only
    ]
  )
  extractor = None
  for split, shard in targets:
    name = cache_subdir_name(split, shard)
    sub = cache_root / name
    sub.mkdir(parents=True, exist_ok=True)
    removed = _cleanup_broken_links(sub)
    if removed:
      print(f"[prefetch:{name}] cleaned {removed} broken symlinks", flush=True)
    rows = load_split_rows(args.dataset, split, shard=shard)
    paths = _expected_paths(sub, rows)
    missing = [(p, r) for p, r in zip(paths, rows) if not p.exists()]
    cached = len(paths) - len(missing)
    print(
      f"[prefetch:{name}] total={len(paths)} cached={cached} "
      f"missing={len(missing)} free_local={_free_gb(sub):.1f}GiB "
      f"free_shm={_free_gb(args.shm_root):.1f}GiB",
      flush=True,
    )
    if not missing:
      continue
    if extractor is None:
      extractor = HiddenExtractor(args.model)
    shm_sub = args.shm_root / key / name
    t0, done_toks, shm_used = time.perf_counter(), 0, 0
    for i, (path, row) in enumerate(missing, start=1):
      ids = token_ids(row)[:-1]
      states = extractor(ids)
      use_shm = split == "train" and _free_gb(sub) < args.min_free_gb
      if use_shm:
        assert _free_gb(args.shm_root) >= 2.0, "shm out of space"
        shm_sub.mkdir(parents=True, exist_ok=True)
        real = shm_sub / path.name
        tmp = real.with_name(real.name + ".tmp")
        torch.save(tuple(h.cpu() for h in states), tmp)
        os.replace(tmp, real)
        if path.is_symlink() or path.exists():
          path.unlink()
        path.symlink_to(real)
        shm_used += 1
      else:
        tmp = path.with_name(path.name + ".tmp")
        torch.save(tuple(h.cpu() for h in states), tmp)
        os.replace(tmp, path)
      done_toks += len(ids)
      if i == 1 or i % 50 == 0 or i == len(missing):
        dt = max(time.perf_counter() - t0, 1e-6)
        eta = dt / i * (len(missing) - i)
        tps = done_toks / dt
        print(
          f"[prefetch:{name}] {i}/{len(missing)} ({tps:.0f} tok/s, "
          f"free={_free_gb(sub):.1f}GiB, shm={shm_used}, eta={eta:.0f}s)",
          flush=True,
        )

  if extractor is not None:
    del extractor
    torch.cuda.empty_cache()
  cmd_status(args)

def cmd_teardown(args):
  key = model_cache_key(args.model)
  cache_root = args.cache / key
  keep = cache_root / ".keep"
  if keep.exists():
    keep.unlink()
    print(f"[teardown] removed {keep}", flush=True)

  for name in ("valid", "train_shard0", "train_shard1", "test"):
    sub = cache_root / name
    if sub.is_symlink():
      sub.unlink()
      print(f"[teardown] unlinked {sub}", flush=True)
    elif sub.is_dir():
      shutil.rmtree(sub)
      print(f"[teardown] removed {sub}", flush=True)

  if args.shm_root.exists():
    shutil.rmtree(args.shm_root)
    print(f"[teardown] removed {args.shm_root}", flush=True)

  # Restore persistent model & data back to local disk before freeing FS.
  _restore_dir(ROOT / "model", args.workers, "model")
  assert model_cache_key(args.model) == key, "model_cache_key changed!"
  _restore_dir(ROOT / "data", args.workers, "data")

  if args.fs_root.exists():
    shutil.rmtree(args.fs_root)
    print(f"[teardown] removed {args.fs_root}", flush=True)
  cmd_status(args)

def main():
  p = argparse.ArgumentParser()
  p.add_argument(
    "cmd", choices=("status", "setup", "prefetch", "teardown"),
  )
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument("--fs-root", type=Path, default=DEFAULT_FS_ROOT)
  p.add_argument("--shm-root", type=Path, default=DEFAULT_SHM_ROOT)
  p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
  p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
  p.add_argument(
    "--only", action="append",
    choices=("valid", "train_shard0", "train_shard1"),
  )
  args = p.parse_args()

  {
    "status":   cmd_status,
    "setup":    cmd_setup,
    "prefetch": cmd_prefetch,
    "teardown": cmd_teardown,
  }[args.cmd](args)

if __name__ == "__main__":
  main()
