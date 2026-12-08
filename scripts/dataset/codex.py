import argparse
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.dataset.dp import mark_interval

MODEL = str(ROOT / "model/qwen")
DATA_PATH = ROOT / "data/swe_chat/codex.jsonl"
OUT_DIR = ROOT / "dataset/codex"
MAX_PROMPT_TOKENS = 8192
SAMPLE_TEMPS = (0.6, 0.7, 0.8)
SEED = 1120
BOILER_PREFIXES = (
  "# AGENTS.md instructions",
  "<environment_context>",
  "<recommended_plugins>",
  "<permissions instructions>",
  "<collaboration_mode>",
  "<user_instructions>",
  "<INSTRUCTIONS>",
  "<skill>",
)

def is_boiler(text):
  head = text.lstrip()
  return any(head.startswith(p) for p in BOILER_PREFIXES)

def strip_prefix(messages):
  first_a = next(
    (i for i, m in enumerate(messages) if m["role"] == "assistant"),
    len(messages),
  )
  head = [
    m for m in messages[:first_a]
    if m["role"] == "user" and not is_boiler(m.get("content") or "")
  ]
  if not head:
    return []
  return [head[-1]] + messages[first_a:]

def msg_len(messages):
  total = 0
  for msg in messages:
    for field in ("content", "reasoning_content", "tool_calls"):
      text = msg.get(field)
      if text:
        total += len(text) if isinstance(text, str) else len(
          json.dumps(text, ensure_ascii=False),
        )
  return total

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

def load_rows(path, tok, max_prompt_tokens):
  rows = []
  with path.open(encoding="utf-8") as stream:
    for line in stream:
      if not line.strip():
        continue
      row = json.loads(line)
      msgs = strip_prefix(row["messages"])
      if not msgs:
        continue
      mlen = msg_len(msgs)
      if (
        mlen > max_prompt_tokens
        and min_prompt_tokens(msgs, tok) > max_prompt_tokens
      ):
        continue
      rows.append({
        "id": row["id"],
        "domain": row["domain"],
        "messages": msgs,
        "len": mlen,
      })
  rows.sort(key=lambda r: r["len"])
  return rows

def split_311(rows, rng):
  train, valid, test = [], [], []
  for i in range(0, len(rows), 5):
    grp = list(rows[i : i + 5])
    rng.shuffle(grp)
    for j, row in enumerate(grp):
      if j < 3:
        train.append(row)
      elif j == 3:
        valid.append(row)
      else:
        test.append(row)
  return train, valid, test

def build_jobs(rows, split, tok, rng, max_prompt_tokens):
  jobs = []
  for row in rows:
    idx = len(jobs)
    thinking = idx % 2 == 0
    temp = 0.0 if (idx // 2) % 2 == 0 else rng.choice(SAMPLE_TEMPS)
    built = sample_turn_prompt(
      row["messages"], tok, rng, max_prompt_tokens, thinking,
    )
    if built is None:
      continue
    prompt, prompt_ids = built
    jobs.append({
      "split": split,
      "id": row["id"],
      "domain": row["domain"],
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
  parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
  parser.add_argument(
    "--max-prompt-tokens", type=int, default=MAX_PROMPT_TOKENS,
  )
  parser.add_argument("--max-tot-tokens", type=int, default=16384)
  parser.add_argument("--seed", type=int, default=SEED)
  args = parser.parse_args()
  assert 0 < args.max_prompt_tokens < args.max_tot_tokens

  from vllm import LLM, SamplingParams

  tok  = AutoTokenizer.from_pretrained(MODEL)
  rng  = random.Random(args.seed)
  rows = load_rows(DATA_PATH, tok, args.max_prompt_tokens)
  tr_rows, va_rows, te_rows = split_311(rows, rng)

  max_p      = args.max_prompt_tokens
  train_jobs = build_jobs(tr_rows, "train", tok, rng, max_p)
  valid_jobs = build_jobs(va_rows, "valid", tok, rng, max_p)
  test_jobs  = build_jobs(te_rows, "test", tok, rng, max_p)
  print(
    f"codex built: train={len(train_jobs)} "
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
