import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copy_locator import create_locator
from evo_infer.copy_locator.common import StageTracker
from evo_infer.copygen import CopyGenHeads
from evo_infer.engine.engine import LLMEngine
from evo_infer.params import Params
from scripts.eval_common import (
  DOMAINS, MAX_TOKENS, TOKEN_KEYS, DecodeStats, parse_locator_pairs,
  read_rows,
)
from scripts.train.dp import mark_interval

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

def dp_copy_counts(prompt, tokens, cot_end_ids, stop_ids):
  """Count DP copies using the same CoT boundary as the decoder."""
  if tokens and tokens[-1] in stop_ids:
    tokens = tokens[:-1]
  cot_tokens = StageTracker(cot_end_ids).segments(tokens).count(1)
  turn = {
    "prompt_ids": prompt,
    "cot_ids": tokens[:cot_tokens],
    "output_ids": tokens[cot_tokens:],
  }
  mark_interval([turn])
  spans = turn["copy_cot"] + turn["copy_output"]
  return sum(right - left for _, left, right in spans), len(spans)

def compute_metrics(counts):
  def ratio(num, den):
    return counts[num] / counts[den] if counts[den] else 0.0

  return {
    "Cov": ratio("drafted_tokens", "dp_copy_tokens"),
    "Acc": ratio("accepted_tokens", "drafted_tokens"),
    "FP0": ratio("zero_accept_proposals", "proposals"),
    "Frag": ratio("proposals", "dp_copy_spans"),
    "TPS": ratio("tokens", "decode_seconds"),
  }

def print_summary(totals):
  print(
    f"{'mode':<9} {'rows':>4} {'tokens':>8} {'e2e tok/s':>10} {'steps':>8} "
    f"{'accepted':>8} {'drafted':>8} {'rollbacks':>9} "
    f"{'Cov':>8} {'Acc':>8} {'FP0':>8} {'Frag':>8} "
    f"{'TPS':>9} {'Time':>9} {'EM vs AR':>10}",
  )
  for mode, c in totals.items():
    n, seconds = c["tokens"], c["seconds"]
    e2e = n / seconds if seconds > 0 else 0.0
    metrics = compute_metrics(c)
    same = f"{c['same_as_ar']}/{c['rows']}"
    print(
      f"{mode:<9} {c['rows']:>4} {n:>8} {e2e:>10.2f} {c['steps']:>8} "
      f"{c['accepted_tokens']:>8} {c['drafted_tokens']:>8} "
      f"{c['rollbacks']:>9} {metrics['Cov']:>8.3f} {metrics['Acc']:>8.3f} "
      f"{metrics['FP0']:>8.3f} {metrics['Frag']:>8.3f} "
      f"{metrics['TPS']:>9.2f} {seconds:>9.2f} {same:>10}",
    )

def benchmark(model, params, tokenizer, samples, locators, args, eos, out):
  think_open = tokenizer.encode("<think>\n", add_special_tokens=False)
  think_end = tokenizer.encode("</think>\n\n", add_special_tokens=False)
  stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
  ar_outputs, totals = [], {}

  def run_mode(mode, copy):
    counts = totals[mode] = Counter()
    engine = LLMEngine(model, params, copy=copy)
    torch.cuda.synchronize()
    for i, (task_id, domain, prompt) in enumerate(samples):
      print(f"{mode} {i + 1}/{len(samples)} {domain} {task_id}", flush=True)
      cot = think_open and prompt[-len(think_open):] == think_open
      cot_end_ids = think_end if cot else ()
      stats = DecodeStats()
      start = perf_counter()
      tokens = engine.generate([prompt], args.max_new_tokens)[0]
      torch.cuda.synchronize()
      seconds = perf_counter() - start
      # Report wall time with the measured prefill phase subtracted.
      decode_seconds = max(0.0, seconds - stats.prefill_seconds)
      if mode == "ar":
        ar_outputs.append(tokens)
      dp_tokens, dp_spans = dp_copy_counts(
        prompt, tokens, cot_end_ids, stop_ids,
      )
      raw = {
        "tokens": len(tokens), "seconds": seconds,
        "decode_seconds": decode_seconds,
        "steps": stats.steps, "accepted_tokens": stats.accepted_tokens,
        "drafted_tokens": stats.drafted_tokens, "rollbacks": stats.rollbacks,
        "proposals": stats.proposals,
        "zero_accept_proposals": stats.zero_accept_proposals,
        "dp_copy_tokens": dp_tokens, "dp_copy_spans": dp_spans,
        "same_as_ar": tokens == ar_outputs[i],
      }
      metrics = compute_metrics(raw)
      result = {
        "task_id": task_id, "domain": domain, "mode": mode,
        "pure_decode_tok_s": metrics["TPS"],
        "Time": seconds, "EM vs AR": raw["same_as_ar"],
        **raw, **metrics,
      }
      print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
      counts.update(raw)
      counts["rows"] += 1
    del engine
    torch.cuda.empty_cache()

  ar_cache = getattr(args, "ar_cache", None)
  if ar_cache is not None and ar_cache.is_file():
    cached = json.loads(ar_cache.read_text(encoding="utf-8"))
    if all(tid in cached for tid, _, _ in samples):
      ar_outputs.extend(cached[tid] for tid, _, _ in samples)
  if not ar_outputs:
    run_mode("ar", None)
    if ar_cache is not None:
      ar_cache.parent.mkdir(parents=True, exist_ok=True)
      payload = {tid: toks for (tid, _, _), toks in zip(samples, ar_outputs)}
      ar_cache.write_text(json.dumps(payload), encoding="utf-8")
  if args.copygen is not None:
    run_mode("copygen", load_plugin(CopyGenHeads(), args.copygen))
  for version, checkpoint in locators.items():
    run_mode(version, load_plugin(create_locator(version), checkpoint))
  print_summary(totals)

def load_qwen(path, chunked_gdn):
  from evo_infer.model.load import load_model
  from evo_infer.model.qwen import QwenForCausalLM

  dtype = torch.get_default_dtype()
  try:
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
      model = QwenForCausalLM(chunked_gdn=chunked_gdn).eval()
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
  parser.add_argument("--copygen", type=Path)
  parser.add_argument("--ar-cache", type=Path)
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
  params = Params(model=model.cfg)
  params.runtime.device = torch.device("cuda")
  params.runtime.max_gen_tokens = args.max_new_tokens
  params.runtime.max_tot_tokens = (
    max(len(prompt) for _, _, prompt in samples) + args.max_new_tokens
  )
  params.model.eos_token_id = eos if isinstance(eos, int) else eos[0]
  warm = LLMEngine(model, params)
  warm.generate([samples[0][2][:1]], 2)
  del warm
  torch.cuda.empty_cache()
  torch.cuda.synchronize()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("w", encoding="utf-8") as out:
    benchmark(model, params, tokenizer, samples, locators, args, eos, out)

if __name__ == "__main__":
  main()
