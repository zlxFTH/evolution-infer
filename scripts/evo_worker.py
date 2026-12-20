import argparse
from dataclasses import replace
import gc
import importlib
import json
from pathlib import Path
import runpy
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

DEFAULT_QUEUE = Path("/tmp/evo_worker_queue")
RELOAD_PREFIXES = (
  "evo_infer.params",
  "evo_infer.cache.",
  "evo_infer.engine.",
  "evo_infer.l_locator",
  "evo_infer.r_locator",
  "evo_infer.copy_locator",
  "evo_infer.copygen.",
  "evo_infer.dspark.",
  "evo_infer.mix.",
  "scripts.bench_vllm_ar",
  "scripts.bench_evo_infer_ar",
)

def _ensure_dirs(queue_dir):
  for sub in ("pending", "running", "done", "failed"):
    (queue_dir / sub).mkdir(parents=True, exist_ok=True)

def _hot_reload():
  targets = [
    name for name in sys.modules
    if any(name == p or name.startswith(p) for p in RELOAD_PREFIXES)
  ]
  for name in sorted(targets):
    parent = name.rsplit(".", 1)[0] if "." in name else ""
    if parent and parent not in sys.modules:
      sys.modules.pop(name, None)
      continue
    mod = sys.modules.get(name)
    if mod is not None:
      importlib.reload(mod)

def _build_params(job, params_mod):
  d = params_mod.Params()
  def _ov(dc, key):
    val = job.get(key)
    return replace(dc, **val) if val else dc

  rt = replace(d.runtime, max_tot_tokens=job.get("max_len", 16384))
  sc = replace(d.scheduler, max_seqs=job.get("batch_size", 16))
  ca = replace(
    d.cache,
    gpu_memory_utilization=job.get(
      "gpu_memory_utilization", d.cache.gpu_memory_utilization,
    ),
  )
  return params_mod.Params(
    runtime=rt,
    scheduler=sc,
    cache=ca,
    spec=_ov(d.spec, "spec"),
    copygen=_ov(d.copygen, "copygen"),
    l_locator=_ov(d.l_locator, "l_locator"),
    r_locator=_ov(d.r_locator, "r_locator"),
    dspark=_ov(d.dspark, "dspark"),
    mix=_ov(d.mix, "mix"),
  )

def _run_job(model, job, torch):
  _hot_reload()
  if job.get("script"):
    try:
      runpy.run_path(job["script"], init_globals={"MODEL": model, "JOB": job})
    finally:
      gc.collect()
      torch.cuda.empty_cache()
    return

  import evo_infer.params as params_mod
  from evo_infer.engine.llm import LLM
  from scripts.bench_evo_infer_ar import run_group
  from scripts.bench_vllm_ar import (
    DATASET_DIR, DISPLAY_NAMES, DOMAINS, MODEL, REF_LEN_SCALE,
    build_summary, load_test_groups, print_summary,
  )

  params = _build_params(job, params_mod)
  model.params = params
  llm = None
  log_fp = None
  try:
    if job.get("log"):
      lp = Path(job["log"])
      lp.parent.mkdir(parents=True, exist_ok=True)
      log_fp = lp.open("w", encoding="utf-8")

    def emit(msg):
      print(msg, flush=True)
      if log_fp is not None:
        log_fp.write(msg + "\n")
        log_fp.flush()

    llm = LLM(model, params)
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()

    groups = load_test_groups(
      Path(job.get("dataset_dir", DATASET_DIR)),
      split=job.get("split", "test"),
    )
    domains = tuple(job.get("domains") or DOMAINS)
    modes = tuple(job.get("modes") or ("cot_on", "cot_off"))
    limit = job.get("limit")
    out_path = Path(job["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = {
      "backend": "evo_infer",
      "model": str(MODEL),
      "gpu": torch.cuda.get_device_name(0),
      "torch_version": torch.__version__,
      "batch_size": params.scheduler.max_seqs,
      "temperature": params.runtime.temperature,
      "ref_len_scale": REF_LEN_SCALE,
      "max_len": params.runtime.max_tot_tokens,
      "gpu_memory_utilization": params.cache.gpu_memory_utilization,
      "spec_mode": params.spec.mode,
      "decode_cuda_graph": True,
    }
    for k in ("spec", "l_locator", "r_locator", "copygen", "dspark", "mix"):
      if job.get(k):
        config[f"{k}_overrides"] = job[k]

    raw = {}
    for dom in domains:
      for mode in modes:
        items = groups.get((dom, mode), [])
        if limit is not None:
          items = items[:limit]
        if not items:
          continue
        m = run_group(llm, items, params)
        raw[(dom, mode)] = m
        emit(
          f"[{DISPLAY_NAMES[dom]:18s} | {mode:7s}] "
          f"reqs={m['num_reqs']:3d} out={m['output_tokens']:6d} "
          f"time={m['wall_time_s']:6.1f}s "
          f"out_tok/s={m['output_tok_s']:6.1f} "
          f"tot_tok/s={m['total_tok_s']:6.1f} cut={m['truncated']}",
        )
        payload = {"config": config, "results": build_summary(raw)}
        out_path.write_text(
          json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
          encoding="utf-8",
        )

    summary = build_summary(raw)
    print_summary(summary)
    emit(f"\nSaved evo_infer result to {out_path}")
  finally:
    if log_fp is not None:
      log_fp.close()
    torch.cuda.synchronize()
    del llm
    gc.collect()
    torch.cuda.empty_cache()

def serve(args):
  import torch
  from evo_infer.model.qwen import load_qwen
  from evo_infer.params import Params

  _ensure_dirs(args.queue)
  stop_file = args.queue / "STOP"
  stop_file.unlink(missing_ok=True)
  model = load_qwen(args.model, Params())
  print("READY", flush=True)

  while not stop_file.is_file():
    pending = sorted((args.queue / "pending").glob("*.json"))
    if not pending:
      time.sleep(1.0)
      continue
    src = pending[0]
    run_path = args.queue / "running" / src.name
    src.rename(run_path)
    job = json.loads(run_path.read_text(encoding="utf-8"))
    print(f"\n=== JOB START {src.name} ===", flush=True)
    try:
      _run_job(model, job, torch)
      run_path.rename(args.queue / "done" / src.name)
      print(f"=== JOB DONE {src.name} ===", flush=True)
    except (Exception, KeyboardInterrupt):
      err = traceback.format_exc()
      print(err, flush=True)
      if job.get("log"):
        with Path(job["log"]).open("a", encoding="utf-8") as f:
          f.write(err + "\n")
      if run_path.exists():
        run_path.rename(args.queue / "failed" / src.name)

def submit(args):
  _ensure_dirs(args.queue)
  ts = time.strftime("%Y%m%d_%H%M%S")
  name = args.name or f"job_{ts}"
  job = {
    "out": str(args.out),
    "log": str(args.log) if args.log else None,
    "script": str(args.script) if args.script else None,
    "domains": args.domains.split(",") if args.domains else None,
    "modes": args.modes.split(",") if args.modes else None,
    "split": args.split,
    "limit": args.limit,
    "batch_size": args.batch_size,
    "max_len": args.max_len,
  }
  if args.gpu_mem is not None:
    job["gpu_memory_utilization"] = args.gpu_mem
  for key, raw in (
    ("spec", args.spec),
    ("l_locator", args.l_cfg),
    ("r_locator", args.r_cfg),
    ("copygen", args.copygen_cfg),
    ("dspark", args.dspark_cfg),
    ("mix", args.mix_cfg),
  ):
    if raw:
      job[key] = json.loads(raw)

  tmp = args.queue / f".{ts}_{name}.tmp"
  dst = args.queue / "pending" / f"{ts}_{name}.json"
  tmp.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
  tmp.rename(dst)
  print(f"Submitted {dst}")

def status(args):
  _ensure_dirs(args.queue)
  for sub in ("pending", "running", "done", "failed"):
    files = sorted((args.queue / sub).glob("*.json"))
    print(f"{sub}: {[f.name for f in files]}")

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
  p.add_argument("--serve", action="store_true")
  p.add_argument("--submit", action="store_true")
  p.add_argument("--status", action="store_true")
  p.add_argument("--stop", action="store_true")
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--name", type=str)
  p.add_argument("--out", type=Path)
  p.add_argument("--log", type=Path)
  p.add_argument("--script", type=Path)
  p.add_argument("--domains", type=str)
  p.add_argument("--modes", type=str)
  p.add_argument("--split", type=str, default="test")
  p.add_argument("--limit", type=int)
  p.add_argument("--gpu-mem", type=float, default=None)
  p.add_argument("--batch-size", type=int, default=16)
  p.add_argument("--max-len", type=int, default=16384)
  p.add_argument("--spec", type=str)
  p.add_argument("--l-cfg", type=str)
  p.add_argument("--r-cfg", type=str)
  p.add_argument("--copygen-cfg", type=str)
  p.add_argument("--dspark-cfg", type=str)
  p.add_argument("--mix-cfg", type=str)
  args = p.parse_args()

  if args.serve:
    serve(args)
  elif args.submit:
    assert args.out, "--out is required for --submit"
    submit(args)
  elif args.status:
    status(args)
  elif args.stop:
    _ensure_dirs(args.queue)
    (args.queue / "STOP").touch()
    print("Sent STOP")
  else:
    p.print_help()

if __name__ == "__main__":
  main()
