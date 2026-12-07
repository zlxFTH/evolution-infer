import argparse
import json
import random
import sys
from itertools import zip_longest
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.train.dp import mark_interval

MODEL = str(ROOT / "model/qwen")
SOURCES = (
  ROOT / "data/copygen/copygen.jsonl",
  ROOT / "data/swe_chat/claude.jsonl",
  ROOT / "data/swe_chat/codex.jsonl",
  ROOT / "data/wildchat/wildchat.jsonl",
  ROOT / "data/open_perfectblend/open_perfectblend.jsonl",
)

def split_copygen(rows, rng):
  tr_all = [r for r in rows if r["split"] == "train"]
  te = [r for r in rows if r["split"] == "test"]
  rng.shuffle(tr_all)
  rng.shuffle(te)
  cut = len(tr_all) * 3 // 5
  return tr_all[:cut], tr_all[cut:], te

def split_open(rows, rng):
  pool = list(rows)
  rng.shuffle(pool)
  c1 = len(pool) * 3 // 10
  c2 = len(pool) * 5 // 10
  return pool[:c1], pool[c1:c2], pool[c2:]

def sample_turn_prompt(
  messages, tok, rng, max_prompt_tokens, enable_thinking=True,
):
  valid = []
  total = 0
  for idx, msg in enumerate(messages):
    # The prompt ends before the assistant message at idx.
    if idx > 0 and msg["role"] == "assistant":
      valid.append(idx)
    for field in ("content", "reasoning_content", "tool_calls"):
      text = msg.get(field)
      if not text:
        continue
      if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
      total += len(tok.encode(text, add_special_tokens=False))
    if total > max_prompt_tokens:
      break
  if (
    not valid and messages and total <= max_prompt_tokens
    and messages[-1]["role"] != "assistant"
  ):
    valid.append(len(messages))
  if not valid:
    return None
  choice = rng.choice(valid)
  for idx in reversed(valid[:valid.index(choice) + 1]):
    prompt = tok.apply_chat_template(
      messages[:idx], tokenize=False, preserve_thinking=True,
      reasoning_effort="medium", add_generation_prompt=True,
      enable_thinking=enable_thinking,
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) <= max_prompt_tokens:
      return prompt, ids
  return None

def collect_jobs(pool, target, split, tok, rng, max_prompt_tokens):
  jobs = []
  for row in pool:
    if len(jobs) >= target:
      break
    thinking = len(jobs) % 2 == 0
    built = sample_turn_prompt(
      row["messages"], tok, rng, max_prompt_tokens, thinking,
    )
    if built is None:
      continue
    prompt, prompt_ids = built
    jobs.append({
      "split": split, "id": row["id"], "domain": row["domain"],
      "prompt": prompt, "prompt_ids": prompt_ids, "thinking": thinking,
    })
  return jobs

def interleave(groups):
  return [
    item for row in zip_longest(*groups) for item in row if item is not None
  ]

def make_example(job, text, tok, finished=True):
  thinking = job.get("thinking", True)
  cot_str, out_str = "", text
  if thinking is True:
    cot, end, out = text.partition("</think>")
    if end:
      cot_str = cot + end + "\n\n"
      out_str = out.lstrip("\n")
  cot_ids = tok.encode(cot_str, add_special_tokens=False) if cot_str else []
  out_ids = tok.encode(out_str, add_special_tokens=False)
  ex = {
    "id": job["id"],
    "domain": job["domain"],
    "prompt": job["prompt"],
    "thinking": thinking,
    "cot": cot_str,
    "output": out_str,
    "prompt_ids": job["prompt_ids"],
    "cot_ids": cot_ids,
    "output_ids": out_ids,
  }
  mark_interval([ex])
  if finished:
    ex["output_ids"] = ex["output_ids"] + [tok.eos_token_id]
  return ex

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--out-dir", type=Path, default=ROOT / "data/dataset")
  parser.add_argument("--n-train", type=int, default=100)
  parser.add_argument("--n-valid", type=int, default=100)
  parser.add_argument("--n-test", type=int, default=100)
  parser.add_argument("--max-tot-tokens", type=int, default=16384)
  parser.add_argument("--seed", type=int, default=1120)
  args = parser.parse_args()
  assert args.max_tot_tokens > 1

  from vllm import LLM, SamplingParams

  tok = AutoTokenizer.from_pretrained(MODEL)
  rng = random.Random(args.seed)
  by_dom = {}
  for path in SOURCES:
    if not path.is_file():
      continue
    with path.open(encoding="utf-8") as stream:
      for line in stream:
        if line.strip():
          row = json.loads(line)
          by_dom.setdefault(row["domain"], []).append(row)

  tr_groups, va_groups, te_groups = [], [], []
  for dom in sorted(by_dom):
    rows = by_dom[dom]
    splitter = split_copygen if "split" in rows[0] else split_open
    tr_pool, va_pool, te_pool = splitter(rows, rng)
    tr = collect_jobs(
      tr_pool, args.n_train, "train", tok, rng, args.max_tot_tokens - 1,
    )
    va = collect_jobs(
      va_pool, args.n_valid, "valid", tok, rng, args.max_tot_tokens - 1,
    )
    te = collect_jobs(
      te_pool, args.n_test, "test", tok, rng, args.max_tot_tokens - 1,
    )
    print(
      f"{dom}: train={len(tr)} valid={len(va)} test={len(te)}", flush=True,
    )
    tr_groups.append(tr)
    va_groups.append(va)
    te_groups.append(te)

  jobs = (
    interleave(tr_groups) + interleave(va_groups) + interleave(te_groups)
  )
  llm = LLM(
    model=MODEL, dtype="bfloat16", max_model_len=args.max_tot_tokens,
    max_num_seqs=64, max_num_batched_tokens=32768,
    gpu_memory_utilization=0.95, enable_prefix_caching=True,
    enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )
  sps = [
    SamplingParams(
      temperature=0.0,
      max_tokens=args.max_tot_tokens - len(j["prompt_ids"]),
    )
    for j in jobs
  ]
  outputs = llm.generate([j["prompt"] for j in jobs], sps)

  args.out_dir.mkdir(parents=True, exist_ok=True)
  writers = {
    s: (args.out_dir / f"{s}.jsonl").open("w", encoding="utf-8")
    for s in ("train", "valid", "test")
  }
  try:
    for job, out in zip(jobs, outputs):
      ex = make_example(
        job, out.outputs[0].text, tok,
        finished=out.outputs[0].finish_reason == "stop",
      )
      print(json.dumps(ex, ensure_ascii=False), file=writers[job["split"]])
  finally:
    for stream in writers.values():
      stream.close()
  print(f"wrote {len(jobs)} rows to {args.out_dir}", flush=True)

if __name__ == "__main__":
  main()
