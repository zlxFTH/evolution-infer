import argparse
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dp import mark_interval

ROOT = Path(__file__).resolve().parents[2]
MODEL = str(ROOT / "model/qwen")
SOURCES = {
  "copygen": ROOT / "data/copygen/copygen.jsonl",
  "claude": ROOT / "data/swe_chat/claude.jsonl",
  "codex": ROOT / "data/swe_chat/codex.jsonl",
  "wildchat": ROOT / "data/wildchat/wildchat.jsonl",
}

def read_jsonl(path):
  with Path(path).open(encoding="utf-8") as stream:
    return [json.loads(line) for line in stream if line.strip()]

def split_sessions(rows, rng, n_train, n_valid, n_test):
  if rows and "split" in rows[0]:
    tr_pool = [r for r in rows if r["split"] == "train"]
    te_pool = [r for r in rows if r["split"] == "test"]
    rng.shuffle(tr_pool)
    rng.shuffle(te_pool)
    return (
      tr_pool[:n_train],
      tr_pool[n_train : n_train + n_valid],
      te_pool[:n_test],
    )
  pool = list(rows)
  rng.shuffle(pool)
  return (
    pool[:n_train],
    pool[n_train : n_train + n_valid],
    pool[n_train + n_valid : n_train + n_valid + n_test],
  )

def build_turn_prompt(messages, tok, max_prompt_tokens):
  last = None
  for idx, msg in enumerate(messages):
    if msg["role"] == "assistant" and idx > 0:
      prefix = messages[:idx]
      prompt = tok.apply_chat_template(
        prefix, tokenize=False, preserve_thinking=True,
        reasoning_effort="medium", add_generation_prompt=True,
        enable_thinking=True,
      )
      ids = tok.encode(prompt, add_special_tokens=False)
      if len(ids) <= max_prompt_tokens:
        last = (prompt, ids)
  if last is None and messages and messages[-1]["role"] != "assistant":
    prompt = tok.apply_chat_template(
      messages, tokenize=False, preserve_thinking=True,
      reasoning_effort="medium", add_generation_prompt=True,
      enable_thinking=True,
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) <= max_prompt_tokens:
      last = (prompt, ids)
  return last

def make_example(job, text, tok):
  cot, end, out = text.partition("</think>")
  if end:
    cot_str = cot + end + "\n\n"
    out_str = out.lstrip("\n")
  else:
    cot_str, out_str = "", text
  cot_ids = tok.encode(cot_str, add_special_tokens=False) if cot_str else []
  out_ids = tok.encode(out_str, add_special_tokens=False)
  ex = {
    "id": job["id"],
    "domain": job["domain"],
    "prompt": job["prompt"],
    "cot": cot_str,
    "output": out_str,
    "prompt_ids": job["prompt_ids"],
    "cot_ids": cot_ids,
    "output_ids": out_ids,
  }
  mark_interval([ex])
  ex["output_ids"] = ex["output_ids"] + [tok.eos_token_id]
  return ex

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--out-dir", type=Path, default=ROOT / "data/onpolicy")
  parser.add_argument("--n-train", type=int, default=200)
  parser.add_argument("--n-valid", type=int, default=25)
  parser.add_argument("--n-test", type=int, default=30)
  parser.add_argument("--max-prompt-tokens", type=int, default=12288)
  parser.add_argument("--max-gen-tokens", type=int, default=4096)
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()

  from vllm import LLM, SamplingParams

  tok = AutoTokenizer.from_pretrained(MODEL)
  rng = random.Random(args.seed)
  jobs = []
  for name, path in SOURCES.items():
    if not path.is_file():
      continue
    rows = read_jsonl(path)
    by_dom = {}
    for row in rows:
      by_dom.setdefault(row["domain"], []).append(row)
    for dom, group in sorted(by_dom.items()):
      tr, va, te = split_sessions(
        group, rng, args.n_train, args.n_valid, args.n_test,
      )
      for split, subset in (("train", tr), ("valid", va), ("test", te)):
        for row in subset:
          built = build_turn_prompt(
            row["messages"], tok, args.max_prompt_tokens,
          )
          if built is None:
            continue
          prompt, prompt_ids = built
          jobs.append({
            "split": split, "id": row["id"], "domain": dom,
            "prompt": prompt, "prompt_ids": prompt_ids,
          })

  llm = LLM(
    model=MODEL, dtype="bfloat16", max_model_len=16384,
    max_num_seqs=64, max_num_batched_tokens=32768,
    gpu_memory_utilization=0.95, enable_prefix_caching=True,
    enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )
  sp = SamplingParams(temperature=0.0, max_tokens=args.max_gen_tokens)
  outputs = llm.generate([j["prompt"] for j in jobs], sp)

  args.out_dir.mkdir(parents=True, exist_ok=True)
  writers = {
    s: (args.out_dir / f"{s}.jsonl").open("w", encoding="utf-8")
    for s in ("train", "valid", "test")
  }
  try:
    for job, out in zip(jobs, outputs):
      ex = make_example(job, out.outputs[0].text, tok)
      print(json.dumps(ex, ensure_ascii=False), file=writers[job["split"]])
  finally:
    for stream in writers.values():
      stream.close()
  print(f"wrote {len(jobs)} on-policy rows to {args.out_dir}", flush=True)

if __name__ == "__main__":
  main()
