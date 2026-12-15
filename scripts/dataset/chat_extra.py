import argparse
import json
from pathlib import Path
import random
import sys

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.dataset import chatgpt as cg
from scripts.dataset import dspark as ds

OUT_PATH = ROOT / "dataset/chat_extra/train.jsonl"

def load_used_ids(folder):
  used = set()
  for split in ("train", "valid", "test"):
    path = folder / f"{split}.jsonl"
    if not path.is_file():
      continue
    with path.open(encoding="utf-8") as stream:
      for line in stream:
        if line.strip():
          used.add(json.loads(line)["id"])
  return used

def sample_dspark_jobs(by_src, n, tok, rng, max_prompt_tokens):
  sources   = sorted(by_src)
  base, rem = divmod(n, len(sources))
  jobs, seen = [], set()
  for s_idx, src in enumerate(sources):
    rows = by_src[src]
    m    = len(rows)
    k    = min(base + (1 if s_idx < rem else 0), m)
    for i in range(k):
      lo       = i * m // k
      hi       = max(lo + 1, (i + 1) * m // k)
      idx      = len(jobs)
      thinking = idx % 2 == 0
      temp     = 0.0 if (idx // 2) % 2 == 0 else rng.choice(ds.SAMPLE_TEMPS)
      built, picked = None, None
      order = list(range(lo, hi))
      rng.shuffle(order)
      for pos in order:
        cand = rows[pos]
        if cand["id"] in seen:
          continue
        built = ds.sample_turn_prompt(
          cand["messages"], tok, rng, max_prompt_tokens, thinking,
        )
        if built is not None:
          picked = cand
          break
      if built is None:
        continue
      seen.add(picked["id"])
      prompt, prompt_ids = built
      jobs.append({
        "kind":        "dspark",
        "id":          picked["id"],
        "domain":      "dspark",
        "source":      src,
        "prompt":      prompt,
        "prompt_ids":  prompt_ids,
        "thinking":    thinking,
        "temperature": temp,
      })
  return jobs

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--n-chatgpt", type=int, default=1200)
  p.add_argument("--n-dspark", type=int, default=1200)
  p.add_argument("--dataset", type=Path, default=ROOT / "dataset")
  p.add_argument("--out", type=Path, default=OUT_PATH)
  p.add_argument(
    "--max-prompt-tokens", type=int, default=cg.MAX_PROMPT_TOKENS,
  )
  p.add_argument("--max-tot-tokens", type=int, default=16384)
  p.add_argument("--seed", type=int, default=cg.SEED)
  args = p.parse_args()
  assert args.n_chatgpt >= 0 and args.n_dspark >= 0
  assert args.n_chatgpt + args.n_dspark > 0
  assert 0 < args.max_prompt_tokens < args.max_tot_tokens

  from vllm import LLM, SamplingParams

  tok   = AutoTokenizer.from_pretrained(cg.MODEL)
  rng   = random.Random(args.seed)
  max_p = args.max_prompt_tokens
  jobs  = []

  if args.n_chatgpt > 0:
    used_cg = load_used_ids(args.dataset / "chatgpt")
    cg_rows = [
      r for r in cg.load_rows(cg.DATA_PATH, tok, max_p)
      if r["id"] not in used_cg
    ]
    picked  = cg.sample_rows(cg_rows, args.n_chatgpt, rng)
    cg_jobs = cg.build_jobs(picked, "train", tok, rng, max_p)
    for j in cg_jobs:
      j["kind"]   = "chatgpt"
      j["domain"] = "chatgpt"
    jobs.extend(cg_jobs)
    print(
      f"chatgpt_extra: pool={len(cg_rows)} excluded={len(used_cg)} "
      f"jobs={len(cg_jobs)}",
      flush=True,
    )

  if args.n_dspark > 0:
    used_ds = load_used_ids(args.dataset / "dspark")
    by_src  = {
      src: [r for r in rows if r["id"] not in used_ds]
      for src, rows in ds.load_by_source(ds.DATA_PATH, tok, max_p).items()
    }
    by_src  = {src: rows for src, rows in by_src.items() if rows}
    ds_jobs = sample_dspark_jobs(by_src, args.n_dspark, tok, rng, max_p)
    jobs.extend(ds_jobs)
    pool = sum(len(rows) for rows in by_src.values())
    print(
      f"dspark_extra: pool={pool} excluded={len(used_ds)} jobs={len(ds_jobs)}",
      flush=True,
    )

  llm = LLM(
    model=cg.MODEL, dtype="bfloat16", max_model_len=args.max_tot_tokens,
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

  args.out.parent.mkdir(parents=True, exist_ok=True)
  tmp = args.out.with_suffix(".jsonl.tmp")
  with tmp.open("w", encoding="utf-8") as out_f:
    for job, out in zip(jobs, outputs):
      maker = (
        cg.make_example if job["kind"] == "chatgpt" else ds.make_example
      )
      ex = maker(
        job, out.outputs[0].text, tok,
        finished=out.outputs[0].finish_reason == "stop",
      )
      print(json.dumps(ex, ensure_ascii=False), file=out_f)
  tmp.replace(args.out)
  print(f"wrote {len(jobs)} rows to {args.out}", flush=True)

if __name__ == "__main__":
  main()
