import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch

from evo_infer.engine.llm import LLM
from evo_infer.model.qwen import load_qwen
from evo_infer.params import Params
from scripts.bench_vllm_ar import (
  DATASET_DIR, DISPLAY_NAMES, DOMAINS, MODEL, REF_LEN_SCALE, build_summary,
  cap_gen_len, load_test_groups, make_metric, print_summary,
)

OUT_PATH = ROOT / "results/bench_evo_infer_ar.json"

def run_group(llm, items, params):
  max_len  = params.runtime.max_tot_tokens
  prompts  = [ids for ids, _ in items]
  cap_lens = [cap_gen_len(len(ids), ref_len, max_len) for ids, ref_len in items]
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  outputs = llm.generate(prompts, cap_lens)
  torch.cuda.synchronize()
  wall = time.perf_counter() - t0

  p_toks = sum(len(ids) for ids in prompts)
  o_toks = sum(len(out) for out in outputs)
  trunc = sum(not (out and params.model.is_eos(out[-1])) for out in outputs)
  return make_metric(len(items), p_toks, o_toks, wall, trunc)

def run_bench(
  default_out, spec_overrides=None, l_overrides=None, r_overrides=None,
):
  defaults = Params()
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=Path, default=Path(MODEL))
  parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
  parser.add_argument("--out", type=Path, default=default_out)
  parser.add_argument(
    "--batch-size", type=int, default=defaults.scheduler.max_seqs,
  )
  parser.add_argument(
    "--max-len", type=int, default=defaults.runtime.max_tot_tokens,
  )
  parser.add_argument(
    "--gpu-memory-utilization", type=float,
    default=defaults.cache.gpu_memory_utilization,
  )
  parser.add_argument("--domains", type=str)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()

  spec = (
    replace(defaults.spec, **spec_overrides)
    if spec_overrides else defaults.spec
  )
  l_loc = (
    replace(defaults.l_locator, **l_overrides)
    if l_overrides else defaults.l_locator
  )
  r_loc = (
    replace(defaults.r_locator, **r_overrides)
    if r_overrides else defaults.r_locator
  )
  params = Params(
    runtime=replace(defaults.runtime, max_tot_tokens=args.max_len),
    scheduler=replace(defaults.scheduler, max_seqs=args.batch_size),
    cache=replace(
      defaults.cache, gpu_memory_utilization=args.gpu_memory_utilization,
    ),
    spec=spec,
    l_locator=l_loc,
    r_locator=r_loc,
  )

  groups  = load_test_groups(args.dataset_dir)
  domains = (
    tuple(d.strip() for d in args.domains.split(",") if d.strip())
    if args.domains else DOMAINS
  )

  model = load_qwen(args.model, params)
  llm   = LLM(model, params)

  llm.generate([[1, 2, 3, 4]], [16])
  torch.cuda.synchronize()

  config = {
    "backend": "evo_infer",
    "model": str(args.model),
    "gpu": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "batch_size": args.batch_size,
    "temperature": params.runtime.temperature,
    "ref_len_scale": REF_LEN_SCALE,
    "max_len": args.max_len,
    "gpu_memory_utilization": args.gpu_memory_utilization,
    "spec_mode": params.spec.mode,
    "decode_cuda_graph": True,
  }
  if spec_overrides:
    config["spec_overrides"] = spec_overrides
  if l_overrides:
    config["l_overrides"] = l_overrides
  if r_overrides:
    config["r_overrides"] = r_overrides

  raw = {}
  args.out.parent.mkdir(parents=True, exist_ok=True)
  for dom in domains:
    for mode in ("cot_on", "cot_off"):
      items = groups.get((dom, mode), [])
      if args.limit is not None:
        items = items[:args.limit]
      if not items:
        continue
      m = run_group(llm, items, params)
      raw[(dom, mode)] = m
      print(
        f"[{DISPLAY_NAMES[dom]:18s} | {mode:7s}] "
        f"reqs={m['num_reqs']:3d} out={m['output_tokens']:6d} "
        f"time={m['wall_time_s']:6.1f}s "
        f"out_tok/s={m['output_tok_s']:6.1f} "
        f"tot_tok/s={m['total_tok_s']:6.1f} cut={m['truncated']}",
        flush=True,
      )
      payload = {"config": config, "results": build_summary(raw)}
      args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
      )

  summary = build_summary(raw)
  print_summary(summary)
  print(f"\nSaved evo_infer baseline to {args.out}", flush=True)

def main():
  run_bench(OUT_PATH)

if __name__ == "__main__":
  main()
