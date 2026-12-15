import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "model/qwen")
DATASET_DIR = ROOT / "dataset"
OUT_PATH = ROOT / "results/bench_vllm_ar.json"
DOMAINS = (
  "code", "contract", "literature", "codex", "claude", "chatgpt", "dspark",
)
DISPLAY_NAMES = {
  "code": "copygen/code",
  "contract": "copygen/contract",
  "literature": "copygen/literature",
  "codex": "codex",
  "claude": "claude",
  "chatgpt": "chatgpt",
  "dspark": "dspark",
  "Overall": "Overall",
}

def load_test_groups(dataset_dir):
  sources = (
    ("copygen", None),
    ("codex", "codex"),
    ("claude", "claude"),
    ("chatgpt", "chatgpt"),
    ("dspark", "dspark"),
  )
  groups = defaultdict(list)
  for folder, fixed_dom in sources:
    path = dataset_dir / folder / "test.jsonl"
    if not path.is_file():
      continue
    with path.open(encoding="utf-8") as stream:
      for line in stream:
        if not line.strip():
          continue
        row = json.loads(line)
        dom = row["domain"] if fixed_dom is None else fixed_dom
        mode = "cot_on" if row.get("thinking", False) else "cot_off"
        groups[(dom, mode)].append(row["prompt_ids"])
  return groups

def make_metric(num_reqs, prompt_tokens, output_tokens, wall_time_s, truncated):
  wt = max(1e-9, wall_time_s)
  return {
    "num_reqs": num_reqs,
    "prompt_tokens": prompt_tokens,
    "output_tokens": output_tokens,
    "wall_time_s": round(wall_time_s, 3),
    "output_tok_s": round(output_tokens / wt, 2),
    "total_tok_s": round((prompt_tokens + output_tokens) / wt, 2),
    "truncated": truncated,
  }

def merge_metrics(items):
  return make_metric(
    sum(x["num_reqs"] for x in items),
    sum(x["prompt_tokens"] for x in items),
    sum(x["output_tokens"] for x in items),
    sum(x["wall_time_s"] for x in items),
    sum(x["truncated"] for x in items),
  )

def run_group(llm, prompt_id_list, max_len, sampling_cls):
  prompts = [{"prompt_token_ids": ids} for ids in prompt_id_list]
  sps = [
    sampling_cls(temperature=0.0, max_tokens=max_len - len(ids))
    for ids in prompt_id_list
  ]
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  outputs = llm.generate(prompts, sps, use_tqdm=False)
  torch.cuda.synchronize()
  wall = time.perf_counter() - t0

  p_toks = sum(len(ids) for ids in prompt_id_list)
  o_toks = sum(len(out.outputs[0].token_ids) for out in outputs)
  trunc = sum(out.outputs[0].finish_reason != "stop" for out in outputs)
  return make_metric(len(prompt_id_list), p_toks, o_toks, wall, trunc)

def build_summary(raw):
  out = {"cot_on": {}, "cot_off": {}, "all": {}}
  for dom in DOMAINS:
    name = DISPLAY_NAMES[dom]
    on_m = raw.get((dom, "cot_on"))
    off_m = raw.get((dom, "cot_off"))
    if on_m is not None:
      out["cot_on"][name] = on_m
    if off_m is not None:
      out["cot_off"][name] = off_m
    both = [m for m in (on_m, off_m) if m is not None]
    if both:
      out["all"][name] = merge_metrics(both)

  for mode in ("cot_on", "cot_off", "all"):
    items = list(out[mode].values())
    if items:
      out[mode]["Overall"] = merge_metrics(items)
  return out

def print_summary(summary):
  for mode in ("cot_on", "cot_off", "all"):
    print(f"\n=== {mode} ===")
    print(
      f"{'domain':18s} | {'reqs':4s} | {'prompt':7s} | {'output':7s} | "
      f"{'time(s)':7s} | {'out_tok/s':9s} | {'tot_tok/s':9s} | {'cut':3s}",
    )
    for dom in DOMAINS + ("Overall",):
      name = DISPLAY_NAMES[dom]
      m = summary[mode].get(name)
      if m is None:
        continue
      print(
        f"{name:18s} | {m['num_reqs']:4d} | {m['prompt_tokens']:7d} | "
        f"{m['output_tokens']:7d} | {m['wall_time_s']:7.1f} | "
        f"{m['output_tok_s']:9.1f} | {m['total_tok_s']:9.1f} | "
        f"{m['truncated']:3d}",
      )

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=str, default=MODEL)
  parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
  parser.add_argument("--out", type=Path, default=OUT_PATH)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--max-len", type=int, default=16384)
  parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
  parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
  args = parser.parse_args()

  import vllm
  from vllm import LLM, SamplingParams

  groups = load_test_groups(args.dataset_dir)
  llm = LLM(
    model=args.model,
    dtype="bfloat16",
    max_model_len=args.max_len,
    max_num_seqs=args.batch_size,
    max_num_batched_tokens=args.max_num_batched_tokens,
    gpu_memory_utilization=args.gpu_memory_utilization,
    enable_prefix_caching=False,
    enable_chunked_prefill=True,
    enforce_eager=False,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )

  # Warmup CUDA graphs and kernels before timing.
  llm.generate(
    [{"prompt_token_ids": [1, 2, 3, 4]}],
    [SamplingParams(temperature=0.0, max_tokens=16)],
    use_tqdm=False,
  )
  torch.cuda.synchronize()

  config = {
    "model": args.model,
    "gpu": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "vllm_version": vllm.__version__,
    "batch_size": args.batch_size,
    "temperature": 0.0,
    "max_len": args.max_len,
    "max_num_batched_tokens": args.max_num_batched_tokens,
    "gpu_memory_utilization": args.gpu_memory_utilization,
    "enable_prefix_caching": False,
    "enable_chunked_prefill": True,
    "enforce_eager": False,
  }

  raw = {}
  args.out.parent.mkdir(parents=True, exist_ok=True)
  for dom in DOMAINS:
    for mode in ("cot_on", "cot_off"):
      ids_list = groups.get((dom, mode), [])
      if not ids_list:
        continue
      m = run_group(llm, ids_list, args.max_len, SamplingParams)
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
  print(f"\nSaved baseline to {args.out}", flush=True)

if __name__ == "__main__":
  main()
