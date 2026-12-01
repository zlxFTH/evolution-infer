import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from dp import mark_interval

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "tmp/swe_chat"
DATA_DIR = ROOT / "data/swe_chat"
MODEL = str(ROOT / "model/qwen")
REPO_ID = "SALT-NLP/SWE-chat"

def agent_items(agent, limit):
  from huggingface_hub import hf_hub_download
  from pyarrow.parquet import read_table

  def download(p, dest=RAW_DIR):
    return hf_hub_download(REPO_ID, p, repo_type="dataset", local_dir=dest)

  meta = download("sessions.parquet", RAW_DIR / "meta")
  rows = read_table(meta, columns=["session_id", "agent", "transcript_path"])
  items = [
    (r["session_id"], r["transcript_path"]) for r in rows.to_pylist()
    if r["agent"] == agent and r["transcript_path"]
  ]
  if limit and limit > 0:
    items = items[:limit]
  missing = list({p: None for _, p in items if not (RAW_DIR / p).is_file()})
  print(f"{agent}: downloading {len(missing)}/{len(items)} logs", flush=True)
  with ThreadPoolExecutor(16) as pool:
    list(pool.map(download, missing))
  return [(sid, RAW_DIR / p) for sid, p in items]

def read_jsonl(p):
  with Path(p).open(encoding="utf-8") as f:
    for s in f:
      if s.strip():
        yield json.loads(s)

def asst(msgs):
  if not msgs or msgs[-1]["role"] != "assistant":
    msgs.append({
      "role": "assistant", "thinking": "", "content": "", "tool_calls": [],
    })
  return msgs[-1]

def add_txt(m, k, s):
  if s:
    m[k] = f"{m[k]}\n{s}" if m[k] else s

def tool_args(args):
  if isinstance(args, dict):
    return args
  if not args:
    return {}
  try:
    d = json.loads(args)
  except json.JSONDecodeError:
    d = None
  return d if isinstance(d, dict) else {"input": args}

def build(sid, msgs, tok):
  hist, buf, turns = [], [], []
  prev, has_user = "", False

  def render(gen, think):
    # 固定推理档位，避免系统前缀随轮次变化。
    return tok.apply_chat_template(
      hist, tokenize=False, preserve_thinking=True,
      reasoning_effort="medium", add_generation_prompt=gen,
      enable_thinking=bool(think),
    )

  for m in msgs:
    role = m["role"]
    if role != "assistant":
      keep = has_user if role == "tool" else m["content"].strip()
      if keep:
        buf.append(m)
        has_user = has_user or role == "user"
      continue
    think, s = m["thinking"].strip(), m["content"].strip()
    calls = m["tool_calls"]
    if not has_user or not buf or not (think or s or calls):
      continue
    hist.extend(buf)
    buf.clear()
    prefix = render(True, think)
    calls = [dict(c, arguments=tool_args(c["arguments"])) for c in calls]
    hist.append({
      "role": "assistant", "content": s, "reasoning_content": think,
      "tool_calls": calls,
    })
    full = render(False, think)
    # Qwen 在 </think> 前补一个换行。
    cot = f"{think}\n</think>\n\n" if think else ""
    head = prefix + cot
    if not prefix.startswith(prev) or not full.startswith(head):
      raise ValueError(f"{sid}: chat template prefix mismatch")
    turns.append({
      "prompt": prefix[len(prev):], "cot": cot, "output": full[len(head):],
    })
    prev = full
  for t in turns:
    t.update({
      f"{k}_ids": tok.encode(s, add_special_tokens=False) for k, s in t.items()
    })
  if turns:
    mark_interval(turns)
    return {"id": sid, "turns": turns}

def _init(parse):
  from transformers import AutoTokenizer

  global _tok, _parse
  _tok = AutoTokenizer.from_pretrained(MODEL)
  _parse = parse

def _convert(item):
  sid, p = item
  try:
    return build(sid, _parse(p), _tok)
  except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
    print(f"skip {sid}: {exc}", flush=True)
    return None

def run(agent, parse, out_name, limit=0):
  items = agent_items(agent, limit)
  n, p = len(items), DATA_DIR / out_name
  print(f"{agent}: converting {n} logs to {p}", flush=True)
  p.parent.mkdir(parents=True, exist_ok=True)
  written = turns = 0
  with p.open("w", encoding="utf-8") as f, ProcessPoolExecutor(
    8, initializer=_init, initargs=(parse,),
  ) as pool:
    for i, ex in enumerate(pool.map(_convert, items, chunksize=8), 1):
      if ex is not None:
        print(json.dumps(ex, ensure_ascii=False), file=f)
        written += 1
        turns += len(ex["turns"])
      if i % 100 == 0:
        print(f"{agent}: {i}/{n} logs processed", flush=True)
  print(
    f"{agent}: {written}/{n} sessions, {turns} turns, "
    f"{n - written} skipped -> {p}", flush=True,
  )
