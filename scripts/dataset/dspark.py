import argparse
import json
import math
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.dataset.dp import mark_interval

MODEL = str(ROOT / "model/qwen")
DATA_PATH = ROOT / "data/open_perfectblend/open_perfectblend.jsonl"
OUT_DIR = ROOT / "dataset/dspark"
MAX_PROMPT_TOKENS = 8192
SAMPLE_TEMPS = (0.6, 0.7, 0.8)
SEED = 1120

def msg_len(row):
  total = 0
  for msg in row["messages"]:
    for field in ("content", "reasoning_content", "tool_calls"):
      text = msg.get(field)
      if text:
        total += len(text) if isinstance(text, str) else len(
          json.dumps(text, ensure_ascii=False),
        )
  return total

def sample_turn_prompt(
  messages, tok, rng, max_prompt_tokens, enable_thinking=True,
):
  valid = []
  total = 0
  for idx, msg in enumerate(messages):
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

def min_prompt_tokens(messages, tok):
  cut = len(messages)
  for idx, msg in enumerate(messages):
    if idx > 0 and msg["role"] == "assistant":
      cut = idx
      break
  total = 0
  for msg in messages[:cut]:
    for field in ("content", "reasoning_content", "tool_calls"):
      text = msg.get(field)
      if not text:
        continue
      if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
      total += len(tok.encode(text, add_special_tokens=False))
  return total

def load_by_source(path, tok, max_prompt_tokens):
  by_src = {}
  with path.open(encoding="utf-8") as stream:
    for line in stream:
      if not line.strip():
        continue
      row = json.loads(line)
      if (
        msg_len(row) > max_prompt_tokens
        and min_prompt_tokens(row["messages"], tok) > max_prompt_tokens
      ):
        continue
      by_src.setdefault(row.get("source", ""), []).append(row)
  for rows in by_src.values():
    rows.sort(key=msg_len)
  return by_src

def sample_split(by_src, n, split, tok, rng, max_prompt_tokens):
  sources = sorted(by_src)
  k = math.ceil(n / len(sources))
  jobs = []
  for src in sources:
    rows = by_src[src]
    m = len(rows)
    for i in range(k):
      lo = i * m // k
      hi = max(lo + 1, (i + 1) * m // k)
      idx = len(jobs)
      thinking = idx % 2 == 0
      temp = 0.0 if (idx // 2) % 2 == 0 else rng.choice(SAMPLE_TEMPS)
      built = None
      picked = None
      for _ in range(min(16, hi - lo)):
        cand = rows[rng.randrange(lo, hi)]
        built = sample_turn_prompt(
          cand["messages"], tok, rng, max_prompt_tokens, thinking,
        )
        if built is not None:
          picked = cand
          break
      if built is None:
        continue
      prompt, prompt_ids = built
      jobs.append({
        "split": split,
        "id": picked["id"],
        "domain": picked["domain"],
        "source": src,
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "thinking": thinking,
        "temperature": temp,
      })
  return jobs

def make_example(job, text, tok, finished=True):
  thinking = job["thinking"]
  cot_str, out_str = "", text
  if thinking:
    cot, end, out = text.partition("</think>")
    if end:
      cot_str = cot + end + "\n\n"
      out_str = out.lstrip("\n")
  cot_ids = tok.encode(cot_str, add_special_tokens=False) if cot_str else []
  out_ids = tok.encode(out_str, add_special_tokens=False)
  ex = {
    "id": job["id"],
    "domain": job["domain"],
    "source": job["source"],
    "prompt": job["prompt"],
    "thinking": thinking,
    "temperature": job["temperature"],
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
  parser.add_argument("-n", "--n", type=int, default=200)
  parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
  parser.add_argument(
    "--max-prompt-tokens", type=int, default=MAX_PROMPT_TOKENS,
  )
  parser.add_argument("--max-tot-tokens", type=int, default=16384)
  parser.add_argument("--seed", type=int, default=SEED)
  args = parser.parse_args()
  assert args.n > 0 and 0 < args.max_prompt_tokens < args.max_tot_tokens

  from vllm import LLM, SamplingParams

  tok    = AutoTokenizer.from_pretrained(MODEL)
  rng    = random.Random(args.seed)
  by_src = load_by_source(DATA_PATH, tok, args.max_prompt_tokens)

  max_p = args.max_prompt_tokens
  train_jobs = sample_split(by_src, 3 * args.n, "train", tok, rng, max_p)
  valid_jobs = sample_split(by_src, args.n, "valid", tok, rng, max_p)
  test_jobs  = sample_split(by_src, args.n, "test", tok, rng, max_p)
  print(
    f"dspark sampled: train={len(train_jobs)} "
    f"valid={len(valid_jobs)} test={len(test_jobs)}",
    flush=True,
  )

  jobs = train_jobs + valid_jobs + test_jobs
  llm = LLM(
    model=MODEL, dtype="bfloat16", max_model_len=args.max_tot_tokens,
    max_num_seqs=64, max_num_batched_tokens=8192,
    gpu_memory_utilization=0.95, enable_prefix_caching=True,
    enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )
  sps = [
    SamplingParams(
      temperature=j["temperature"],
      seed=args.seed + i,
      max_tokens=args.max_tot_tokens - len(j["prompt_ids"]),
    )
    for i, j in enumerate(jobs)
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
