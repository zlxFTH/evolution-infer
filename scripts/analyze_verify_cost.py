import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch

from evo_infer.cache.cache import BatchContext, PagedCache
from evo_infer.model.qwen import load_qwen
from evo_infer.params import Params, Runtime, Scheduler

DEFAULT_BATCH_SIZES = (1, 4, 8, 16, 32, 64)
DEFAULT_VERIFY_LENS = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128)
DEFAULT_CTX_LENS    = (4096,)
MODES               = ("all_verify", "single_verify")

def _parse_ints(text):
  return tuple(int(x.strip()) for x in text.split(",") if x.strip())

def _build_batch(q_lens, ctx_len, pages_per_seq, block_size, device):
  positions, input_ids, kv_slots = [], [], []
  q_offsets, kv_lens, block_tables = [0], [], []
  for i, q_len in enumerate(q_lens):
    table = list(range(i * pages_per_seq, (i + 1) * pages_per_seq))
    block_tables.append(table)
    for step in range(q_len):
      pos = ctx_len + step
      positions.append(pos)
      input_ids.append(1 + (pos % 1024))
      kv_slots.append(table[pos // block_size] * block_size + pos % block_size)
    q_offsets.append(len(input_ids))
    kv_lens.append(ctx_len + q_len)

  gdn_ids = list(range(len(q_lens)))
  ctx = BatchContext(
    False, q_offsets, list(q_lens), kv_lens,
    torch.tensor(kv_slots, dtype=torch.long, device=device),
    block_tables, gdn_ids,
    torch.tensor(q_offsets, dtype=torch.int32, device=device),
    torch.tensor(gdn_ids, dtype=torch.int32, device=device),
    max(q_lens),
  )
  return (
    torch.tensor(positions, dtype=torch.long, device=device),
    torch.tensor(input_ids, dtype=torch.long, device=device),
    ctx,
  )

@torch.inference_mode()
def _measure_ms(model, cache, positions, ids, ctx, warmup, iters):
  for _ in range(warmup):
    cache.conv_buf.zero_()
    cache.recur_buf.zero_()
    model(positions, ids, cache, False, ctx)
  torch.cuda.synchronize()

  times = []
  for _ in range(iters):
    cache.conv_buf.zero_()
    cache.recur_buf.zero_()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    model(positions, ids, cache, False, ctx)
    t1.record()
    torch.cuda.synchronize()
    times.append(t0.elapsed_time(t1))

  times.sort()
  med = statistics.median(times)
  p95 = times[min(int(len(times) * 0.95), len(times) - 1)]
  return round(med, 4), round(p95, 4)

def _fit_cost_ratio(verify_lens, median_ms):
  base = median_ms[0]
  xs   = [k - 1 for k in verify_lens]
  ys   = [t / base - 1.0 for t in median_ms]
  sxx  = sum(x * x for x in xs)
  sxy  = sum(x * y for x, y in zip(xs, ys))
  c    = sxy / sxx if sxx > 0 else 0.0

  y_mean = sum(ys) / len(ys)
  ss_res = sum((y - c * x) ** 2 for x, y in zip(xs, ys))
  ss_tot = sum((y - y_mean) ** 2 for y in ys)
  r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
  return round(c, 6), round(r2, 6)

def _print_table(gpu, ctx_len, verify_lens, rows):
  show_k = [k for k in (1, 8, 16, 32, 64, 128) if k in verify_lens]
  hdr = (
    f"{'mode':<13s} | {'B':>3s} | "
    + " | ".join(f"{f'K={k}':>7s}" for k in show_k)
    + f" | {'c':>7s} | {'R^2':>6s}"
  )
  print(f"\n=== {gpu} | ctx_len={ctx_len} (latency in ms) ===", flush=True)
  print(hdr, flush=True)
  print("-" * len(hdr), flush=True)
  for r in rows:
    by_k = {p["k"]: p["median_ms"] for p in r["points"]}
    vals = " | ".join(f"{by_k[k]:7.2f}" for k in show_k)
    print(
      f"{r['mode']:<13s} | {r['batch_size']:3d} | {vals} | "
      f"{r['cost_ratio']:7.5f} | {r['r2']:6.4f}",
      flush=True,
    )

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--output", type=Path, default=ROOT / "results/verify_cost.json",
  )
  p.add_argument(
    "--batch-sizes", default=",".join(map(str, DEFAULT_BATCH_SIZES)),
  )
  p.add_argument(
    "--verify-lens", default=",".join(map(str, DEFAULT_VERIFY_LENS)),
  )
  p.add_argument(
    "--ctx-lens", default=",".join(map(str, DEFAULT_CTX_LENS)),
  )
  p.add_argument("--warmup", type=int, default=5)
  p.add_argument("--iters", type=int, default=20)
  args = p.parse_args()

  batch_sizes = _parse_ints(args.batch_sizes)
  verify_lens = _parse_ints(args.verify_lens)
  ctx_lens    = _parse_ints(args.ctx_lens)
  assert verify_lens[0] == 1, "--verify-lens must start with 1"

  max_b  = max(batch_sizes)
  params = Params(
    runtime=Runtime(device="cuda"),
    scheduler=Scheduler(max_num_seqs=max_b),
  )
  model      = load_qwen(args.model, params).requires_grad_(False)
  device     = params.runtime.device
  block_size = params.cache.block_size
  gpu        = torch.cuda.get_device_name(0)

  results = []
  for ctx_len in ctx_lens:
    pages_per_seq = (ctx_len + max(verify_lens) + block_size - 1) // block_size
    ctx_rows      = []
    b1_cache      = None

    for b in batch_sizes:
      try:
        cache = PagedCache(b * pages_per_seq, params)
        for layer_k, layer_v in zip(cache.k_cache, cache.v_cache):
          if layer_k is not None:
            layer_k.zero_()
            layer_v.zero_()
      except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"[skip] ctx={ctx_len} B={b}: KV cache OOM", flush=True)
        continue

      for mode in MODES:
        if b == 1 and mode == "single_verify" and b1_cache is not None:
          rec = {**b1_cache, "mode": mode}
          ctx_rows.append(rec)
          results.append(rec)
          continue

        points, meds = [], []
        oom = False
        for k in verify_lens:
          q_lens = (
            [k] * b if mode == "all_verify" else [k] + [1] * (b - 1)
          )
          pos, ids, ctx = _build_batch(
            q_lens, ctx_len, pages_per_seq, block_size, device,
          )
          try:
            med, p95 = _measure_ms(
              model, cache, pos, ids, ctx, args.warmup, args.iters,
            )
          except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(
              f"[skip] ctx={ctx_len} B={b} {mode} K={k}: OOM", flush=True,
            )
            oom = True
            break
          meds.append(med)
          points.append({
            "k": k, "total_tokens": sum(q_lens),
            "median_ms": med, "p95_ms": p95,
          })

        if not oom:
          c, r2 = _fit_cost_ratio(verify_lens, meds)
          base  = meds[0]
          for pt in points:
            pt["norm_cost"] = round(pt["median_ms"] / base, 5)
          rec = {
            "ctx_len":    ctx_len,
            "mode":       mode,
            "batch_size": b,
            "base_ms":    base,
            "cost_ratio": c,
            "r2":         r2,
            "points":     points,
          }
          if b == 1 and mode == "all_verify":
            b1_cache = rec
          ctx_rows.append(rec)
          results.append(rec)
          print(
            f"[ctx={ctx_len} B={b:2d} {mode:<13s}] "
            f"base={base:.2f}ms c={c:.5f} R2={r2:.4f}",
            flush=True,
          )

      del cache
      torch.cuda.empty_cache()

    _print_table(gpu, ctx_len, verify_lens, ctx_rows)

  payload = {
    "config": {
      "gpu":           gpu,
      "torch_version": torch.__version__,
      "cuda_version":  torch.version.cuda,
      "model":         str(args.model),
      "batch_sizes":   list(batch_sizes),
      "verify_lens":   list(verify_lens),
      "ctx_lens":      list(ctx_lens),
      "warmup":        args.warmup,
      "iters":         args.iters,
    },
    "results": results,
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  tmp = args.output.with_suffix(".json.tmp")
  tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  tmp.replace(args.output)
  print(f"\nsaved {args.output}", flush=True)

if __name__ == "__main__":
  main()
