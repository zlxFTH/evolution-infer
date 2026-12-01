import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from copy_locator import create_locator, generate_copy_locator
from copygen import CopyGenHeads, generate_copygen
from infer.spec_decode import DecodeStats
from scripts.data.build_splits import MAX_TOKENS, TOKEN_KEYS
from scripts.eval_common import DOMAINS, parse_locator_pairs, read_rows

def extract_eval_prompt(row):
  """Use the last copy turn whose full prompt fits the 16K prefix cap.

  Return None when a conversation has no eligible turn.
  """
  if "turns" not in row:
    return row["prompt_ids"]
  prefix, end = [], 0
  for turn in row["turns"]:
    prompt = turn["prompt_ids"]
    if len(prefix) + len(prompt) > MAX_TOKENS:
      break
    prefix.extend(prompt)
    if turn.get("copy_cot") or turn.get("copy_output"):
      end = len(prefix)
    for key in TOKEN_KEYS[1:]:
      prefix.extend(turn.get(key, ()))
  return prefix[:end] if end else None

def sample_rows(rows, per_domain, seed):
  grouped = {domain: [] for domain in DOMAINS}
  for row in rows:
    prompt = extract_eval_prompt(row)
    if prompt:
      domain = row["domain"]
      grouped.setdefault(domain, []).append((row["id"], domain, prompt))
  rng = random.Random(seed)
  return [
    sample
    for pool in grouped.values()
    for sample in rng.sample(pool, min(per_domain, len(pool)))
  ]

def load_plugin(plugin, checkpoint):
  plugin.cuda().eval()
  plugin.load_state_dict(
    torch.load(checkpoint, map_location="cpu", weights_only=True),
  )
  return plugin

def print_summary(totals):
  print(
    f"{'mode':<9} {'rows':>4} {'tokens':>8} {'seconds':>9} "
    f"{'e2e tok/s':>10} {'decode tok/s':>12} {'steps':>8} "
    f"{'accepted':>8} {'drafted':>8} {'rollbacks':>9} {'same_as_ar':>10}",
  )
  for mode, c in totals.items():
    n, seconds = c["tokens"], c["seconds"]
    decode_seconds = c["decode_seconds"]
    e2e = n / seconds if seconds > 0 else 0.0
    decode = n / decode_seconds if decode_seconds > 0 else 0.0
    same = f"{c['same_as_ar']}/{c['rows']}"
    print(
      f"{mode:<9} {c['rows']:>4} {n:>8} {seconds:>9.2f} "
      f"{e2e:>10.2f} {decode:>12.2f} {c['steps']:>8} "
      f"{c['accepted_tokens']:>8} {c['drafted_tokens']:>8} "
      f"{c['rollbacks']:>9} {same:>10}",
    )

def benchmark(model, cache, tokenizer, samples, locators, args, eos, out):
  think_open = tokenizer.encode("<think>\n", add_special_tokens=False)
  think_end = tokenizer.encode("</think>\n\n", add_special_tokens=False)
  ar_outputs, totals = [], {}

  def run_mode(mode, generate, plugin):
    counts = totals[mode] = Counter()
    torch.cuda.synchronize()
    for i, (task_id, domain, prompt) in enumerate(samples):
      print(f"{mode} {i + 1}/{len(samples)} {domain} {task_id}", flush=True)
      cot = think_open and prompt[-len(think_open):] == think_open
      stats = DecodeStats()
      start = perf_counter()
      tokens = generate(
        model, cache, plugin, prompt, args.max_new_tokens,
        eos_token_id=eos, stats=stats, cot_end_ids=think_end if cot else (),
      )
      torch.cuda.synchronize()
      seconds = perf_counter() - start
      # Report wall time with the measured prefill phase subtracted.
      decode_seconds = max(0.0, seconds - stats.prefill_seconds)
      if mode == "ar":
        ar_outputs.append(tokens)
      n = len(tokens)
      metrics = {
        "tokens": n, "seconds": seconds,
        "steps": stats.steps, "accepted_tokens": stats.accepted_tokens,
        "drafted_tokens": stats.drafted_tokens, "rollbacks": stats.rollbacks,
        "same_as_ar": tokens == ar_outputs[i],
      }
      result = {
        "task_id": task_id, "domain": domain, "mode": mode,
        "pure_decode_tok_s": n / decode_seconds if decode_seconds else 0.0,
        **metrics,
      }
      print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
      counts.update(metrics)
      counts.update(rows=1, decode_seconds=decode_seconds)

  run_mode("ar", generate_copygen, None)
  run_mode(
    "copygen", generate_copygen, load_plugin(CopyGenHeads(), args.copygen),
  )
  for version, checkpoint in locators.items():
    run_mode(
      version, generate_copy_locator,
      load_plugin(create_locator(version), checkpoint),
    )
  print_summary(totals)

def load_qwen(path, chunked_gdn):
  from infer.load import load_model
  from infer.qwen import LLM

  dtype = torch.get_default_dtype()
  try:
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
      model = LLM(chunked_gdn=chunked_gdn).eval()
  finally:
    torch.set_default_dtype(dtype)
  load_model(model, str(path))
  return model

def main():
  parser = argparse.ArgumentParser(description="AR, CopyGen and Locator bench")
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/unified/test.jsonl",
  )
  parser.add_argument("--copygen", type=Path, required=True)
  parser.add_argument(
    "--locators", nargs="+", metavar="VERSION=CHECKPOINT", required=True,
  )
  parser.add_argument("--per-domain", type=int, default=4)
  parser.add_argument("--max-new-tokens", type=int, default=1024)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--chunked-gdn", action="store_true")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.per_domain < 1 or args.max_new_tokens < 1:
    parser.error("--per-domain and --max-new-tokens must be positive")
  locators = parse_locator_pairs(parser, args.locators)
  samples = sample_rows(read_rows(args.data), args.per_domain, args.seed)
  if not samples:
    parser.error("--data contains no eligible prompts")
  if not torch.cuda.is_available():
    parser.error("the 27B benchmark requires CUDA")

  from infer.cache import Cache
  from transformers import AutoTokenizer

  tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
  config = args.model / "generation_config.json"
  eos = json.loads(config.read_text(encoding="utf-8"))["eos_token_id"]
  counts = Counter(domain for _, domain, _ in samples)
  domains = dict.fromkeys((*DOMAINS, *counts))
  sampled = " ".join(f"{d}={counts[d]}" for d in domains)
  print(
    f"loading Qwen3.8-27B for {len(samples)} prompts: {sampled}", flush=True,
  )
  model = load_qwen(args.model, args.chunked_gdn)
  cache = Cache(
    max_len=max(len(prompt) for _, _, prompt in samples) + args.max_new_tokens,
  )
  generate_copygen(model, cache, None, samples[0][2][:1], 2)
  torch.cuda.synchronize()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("w", encoding="utf-8") as out:
    benchmark(model, cache, tokenizer, samples, locators, args, eos, out)

if __name__ == "__main__":
  main()
