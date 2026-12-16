import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from evo_infer.params import Params
from scripts.bench_vllm_ar import (
  DATASET_DIR, DISPLAY_NAMES, DOMAINS, MODEL, REF_LEN_SCALE, build_summary,
  cap_gen_len, load_test_groups, make_metric, print_summary,
)

OUT_PATH = ROOT / "results/bench_hf_ar.json"

def _count_valid(gen_ids, cap_len, params):
  limit = min(len(gen_ids), cap_len)
  for idx in range(limit):
    if params.model.is_eos(gen_ids[idx]):
      return idx + 1, 0
  return limit, 1

def run_group(model, items, batch_size, pad_id, eos_ids, params):
  device  = params.runtime.device
  max_len = params.runtime.max_tot_tokens
  o_toks  = 0
  trunc   = 0
  p_toks  = sum(len(ids) for ids, _ in items)

  torch.cuda.synchronize()
  t0 = time.perf_counter()
  with torch.inference_mode():
    for start in range(0, len(items), batch_size):
      chunk    = items[start : start + batch_size]
      cap_lens = [
        cap_gen_len(len(ids), ref_len, max_len) for ids, ref_len in chunk
      ]
      max_p = max(len(ids) for ids, _ in chunk)
      max_g = max(cap_lens)
      input_ids = torch.full(
        (len(chunk), max_p), pad_id, dtype=torch.long, device=device,
      )
      attn_mask = torch.zeros(
        (len(chunk), max_p), dtype=torch.long, device=device,
      )
      for row, (ids, _) in enumerate(chunk):
        off = max_p - len(ids)
        input_ids[row, off:] = torch.tensor(
          ids, dtype=torch.long, device=device,
        )
        attn_mask[row, off:] = 1

      out = model.generate(
        input_ids=input_ids,
        attention_mask=attn_mask,
        max_new_tokens=max_g,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_id,
        eos_token_id=eos_ids,
      )
      for row, cap_len in enumerate(cap_lens):
        gen_ids = out[row, max_p:].tolist()
        cnt, cut = _count_valid(gen_ids, cap_len, params)
        o_toks += cnt
        trunc  += cut
  torch.cuda.synchronize()
  wall = time.perf_counter() - t0
  return make_metric(len(items), p_toks, o_toks, wall, trunc)

def main():
  params = Params()
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=str, default=MODEL)
  parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
  parser.add_argument("--out", type=Path, default=OUT_PATH)
  parser.add_argument(
    "--batch-size", type=int, default=params.scheduler.max_seqs,
  )
  parser.add_argument("--domains", type=str)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()

  tok = AutoTokenizer.from_pretrained(args.model)
  pad_id = tok.pad_token_id
  eos = params.model.eos_token_id
  eos_ids = list(eos) if isinstance(eos, tuple) else eos

  model = Qwen3_5ForConditionalGeneration.from_pretrained(
    args.model, dtype=params.runtime.dtype,
  ).to(params.runtime.device).eval()

  with torch.inference_mode():
    warm = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=model.device)
    model.generate(
      input_ids=warm,
      max_new_tokens=16,
      do_sample=False,
      use_cache=True,
      pad_token_id=pad_id,
      eos_token_id=eos_ids,
    )
  torch.cuda.synchronize()

  groups = load_test_groups(args.dataset_dir)
  domains = (
    tuple(d.strip() for d in args.domains.split(",") if d.strip())
    if args.domains else DOMAINS
  )
  config = {
    "backend": "transformers",
    "transformers_version": transformers.__version__,
    "model": args.model,
    "gpu": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "batch_size": args.batch_size,
    "temperature": params.runtime.temperature,
    "ref_len_scale": REF_LEN_SCALE,
    "max_len": params.runtime.max_tot_tokens,
  }

  raw = {}
  args.out.parent.mkdir(parents=True, exist_ok=True)
  for dom in domains:
    for mode in ("cot_on", "cot_off"):
      items = groups.get((dom, mode), [])
      if args.limit is not None:
        items = items[:args.limit]
      if not items:
        continue
      m = run_group(model, items, args.batch_size, pad_id, eos_ids, params)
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
  print(f"\nSaved HF transformers baseline to {args.out}", flush=True)

if __name__ == "__main__":
  main()
