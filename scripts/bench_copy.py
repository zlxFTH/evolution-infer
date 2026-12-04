import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copy_locator import VERSION_CHOICES, create_locator
from evo_infer.copygen import CopyGenHeads
from evo_infer.engine.engine import LLMEngine
from evo_infer.model.load import load_model
from evo_infer.model.qwen import QwenForCausalLM
from evo_infer.params import Params
from scripts.eval_common import DecodeStats

DOMAINS = ("code", "contract", "literature")

def think_prompt(ids, enabled, open_suffix, closed_suffix):
  for suffix in (closed_suffix, open_suffix):
    if ids[-len(suffix):] == suffix:
      return ids[:-len(suffix)] + (open_suffix if enabled else closed_suffix)
  raise ValueError("Expected a Qwen thinking suffix at the end of the prompt")

def split_thinking(tokens, enabled, delimiter):
  if not enabled:
    return 0, tokens, None, None
  if delimiter[0] not in tokens:
    return len(tokens), [], False, False
  marker = tokens.index(delimiter[0])
  formatted = tokens[marker : marker + len(delimiter)] == delimiter
  end = marker + (len(delimiter) if formatted else 1)
  return end, tokens[end:], True, formatted

def sample_rows(path, domains, limit):
  paths = [
    (domain, path.parent / f"copygen_test_{domain}.jsonl") for domain in domains
  ] if domains else [(None, path)]
  selected = []
  for domain, file in paths:
    with file.open(encoding="utf-8") as stream:
      rows = list(map(json.loads, stream))
    for row in random.Random(42).sample(rows, min(limit, len(rows))):
      row["domain"] = domain
      selected.append(row)
  return selected

def run_rows(rows, modes, model, params, args):
  runs = []
  for mode, copy in modes:
    engine = LLMEngine(model, params, copy=copy)
    for i, row in enumerate(rows, start=1):
      cot = bool(row["cot_ids"]) if args.cot is None else args.cot
      print(
        f"{i}/{len(rows)} {row['domain'] or 'data'} {mode} starting",
        flush=True,
      )
      stats = DecodeStats(accepted_spans=[] if cot else None)
      t0 = perf_counter()
      tokens = engine.generate(
        [row["prompt_ids"]], args.max_new_tokens,
      )[0]
      torch.cuda.synchronize()
      elapsed = perf_counter() - t0
      runs.append((i, row, mode, tokens, elapsed, stats, cot))
    del engine
    torch.cuda.empty_cache()
  return runs

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_test_code.jsonl",
  )
  parser.add_argument(
    "--domains", nargs="+", choices=DOMAINS,
    help="按域分别抽样，--limit 是每域样本数",
  )
  parser.add_argument("--copygen", type=Path)
  parser.add_argument("--locator", type=Path, required=True)
  parser.add_argument(
    "--locator-version", choices=VERSION_CHOICES, default="v2",
  )
  parser.add_argument("--limit", type=int, default=8)
  parser.add_argument("--max-new-tokens", type=int, default=1024)
  parser.add_argument("--trigger-threshold", type=float, default=0.5)
  parser.add_argument("--min-start-prob", type=float)
  parser.add_argument(
    "--cot", action=argparse.BooleanOptionalAction, default=None,
  )
  parser.add_argument("--skip-ar", action="store_true")
  parser.add_argument("--chunked-gdn", action="store_true")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()

  from transformers import AutoTokenizer

  rows = sample_rows(args.data, args.domains, args.limit)
  tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
  open_suffix = tokenizer.encode("<think>\n", add_special_tokens=False)
  closed_suffix = tokenizer.encode(
    "<think>\n\n</think>\n\n", add_special_tokens=False,
  )
  cot_end_ids = tokenizer.encode("</think>\n\n", add_special_tokens=False)
  if args.cot is not None:
    for row in rows:
      row["prompt_ids"] = think_prompt(
        row["prompt_ids"], args.cot, open_suffix, closed_suffix,
      )
  config = json.loads((args.model / "generation_config.json").read_text())
  eos = config["eos_token_id"]
  stop_ids = {eos} if isinstance(eos, int) else set(eos)

  print(f"loading Qwen for {len(rows)} rows", flush=True)
  torch.set_default_dtype(torch.bfloat16)
  with torch.device("cuda"):
    model = QwenForCausalLM(chunked_gdn=args.chunked_gdn).eval()
  torch.set_default_dtype(torch.float32)
  load_model(model, str(args.model))
  locator = create_locator(args.locator_version).cuda().eval()
  locator.load_state_dict(
    torch.load(args.locator, map_location="cpu", weights_only=True),
  )

  params = Params(model=model.cfg)
  params.runtime.device = torch.device("cuda")
  params.runtime.max_gen_tokens = args.max_new_tokens
  params.runtime.max_tot_tokens = (
    max(len(row["prompt_ids"]) for row in rows) + args.max_new_tokens
  )
  params.model.eos_token_id = eos if isinstance(eos, int) else eos[0]

  modes = [("locator", locator)]
  if args.copygen is not None:
    heads = CopyGenHeads().cuda().eval()
    heads.load_state_dict(
      torch.load(args.copygen, map_location="cpu", weights_only=True),
    )
    modes.insert(0, ("copygen", heads))
  if not args.skip_ar:
    modes.insert(0, ("ar", None))

  warm = LLMEngine(model, params)
  warm.generate([rows[0]["prompt_ids"][:1]], 2)
  del warm
  torch.cuda.empty_cache()
  torch.cuda.synchronize()

  runs = run_rows(rows, modes, model, params, args)
  outputs = {}
  for i, _, mode, tokens, _, _, _ in runs:
    outputs.setdefault(i, {})[mode] = tokens
  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("w", encoding="utf-8") as out:
    for i, row, mode, tokens, elapsed, stats, cot in runs:
      cot_tokens, answer, closed, formatted = split_thinking(
        tokens, cot, cot_end_ids,
      )
      metrics = asdict(stats)
      spans = metrics.pop("accepted_spans")
      cot_accepted = sum(
        max(0, min(cot_tokens - start, length))
        for start, length in spans or ()
      )
      row_result = {
        "task_id": row["id"], "domain": row["domain"], "mode": mode,
        "tokens": len(tokens), "seconds": elapsed,
        "locator_version": (
          args.locator_version if mode == "locator" else None
        ),
        "chunked_gdn": args.chunked_gdn,
        "same_as_ar": (
          tokens == outputs[i]["ar"] if "ar" in outputs[i] else None
        ),
        "same_as_copygen": (
          tokens == outputs[i]["copygen"]
          if "copygen" in outputs[i] else None
        ),
        "stopped": bool(tokens) and tokens[-1] in stop_ids,
        "cot": cot, "cot_tokens": cot_tokens,
        "cot_closed": closed, "cot_delimiter": formatted,
        "cot_accepted_tokens": cot_accepted,
        "prediction": tokenizer.decode(answer, skip_special_tokens=True),
        **metrics,
      }
      print(json.dumps(row_result, ensure_ascii=False), file=out, flush=True)
      print(
        f"{i}/{len(rows)} {mode} tokens={len(tokens)} "
        f"cot={cot_tokens} closed={closed} seconds={elapsed:.2f} "
        f"steps={stats.steps} accepted={stats.accepted_tokens}",
        flush=True,
      )

if __name__ == "__main__":
  main()
