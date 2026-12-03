import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/swe_chat"
DATA_DIR = ROOT / "data/swe_chat"

def agent_items(agent, limit):
  meta = RAW_DIR / "meta/sessions.parquet"
  rows = read_table(meta, columns=["session_id", "agent", "transcript_path"])
  items = [
    (r["session_id"], RAW_DIR / r["transcript_path"])
    for r in rows.to_pylist()
    if r["agent"] == agent and r["transcript_path"]
  ]
  if limit and limit > 0:
    items = items[:limit]
  missing = sum(1 for _, p in items if not p.is_file())
  if missing:
    raise FileNotFoundError(f"{missing} raw logs missing under {RAW_DIR}")
  return items

def read_jsonl(path):
  with Path(path).open(encoding="utf-8") as stream:
    for line in stream:
      if line.strip():
        yield json.loads(line)

def asst(msgs):
  if not msgs or msgs[-1]["role"] != "assistant":
    msgs.append({
      "role": "assistant", "thinking": "", "content": "", "tool_calls": [],
    })
  return msgs[-1]

def add_txt(msg, key, text):
  if text:
    msg[key] = f"{msg[key]}\n{text}" if msg[key] else text

def tool_args(args):
  if isinstance(args, dict):
    return args
  if not args:
    return {}
  try:
    parsed = json.loads(args)
  except json.JSONDecodeError:
    parsed = None
  return parsed if isinstance(parsed, dict) else {"input": args}

def clean_messages(msgs):
  cleaned, has_user, call_ids = [], False, set()
  for msg in msgs:
    role = msg["role"]
    if role == "system":
      if msg.get("content", "").strip():
        cleaned.append({"role": "system", "content": msg["content"]})
      continue
    if role == "user":
      if msg.get("content", "").strip():
        cleaned.append({"role": "user", "content": msg["content"]})
        has_user = True
      continue
    if role == "tool":
      if has_user and msg.get("tool_call_id") in call_ids:
        cleaned.append({
          "role": "tool",
          "tool_call_id": msg.get("tool_call_id", ""),
          "name": msg.get("name", ""),
          "content": msg.get("content", ""),
        })
      continue
    if not has_user:
      continue
    think = msg.get("thinking", "").strip()
    content = msg.get("content", "").strip()
    calls = msg.get("tool_calls", ())
    if not (think or content or calls):
      continue
    call_ids.update(c["id"] for c in calls if c.get("id"))
    cleaned.append({
      "role": "assistant",
      "content": content,
      "reasoning_content": think,
      "tool_calls": [
        dict(call, arguments=tool_args(call.get("arguments")))
        for call in calls
      ],
    })
  return cleaned

def _init(parse):
  global _parse
  _parse = parse

def _convert(item):
  sid, path, domain = item
  try:
    msgs = clean_messages(_parse(path))
    return {"id": sid, "domain": domain, "messages": msgs} if msgs else None
  except (
    AttributeError, KeyError, ValueError, TypeError, json.JSONDecodeError,
  ) as exc:
    print(f"skip {sid}: {exc}", flush=True)
    return None

def run(agent, parse, out_name, domain, limit=0):
  items = [(sid, path, domain) for sid, path in agent_items(agent, limit)]
  out = DATA_DIR / out_name
  out.parent.mkdir(parents=True, exist_ok=True)
  written = 0
  with out.open("w", encoding="utf-8") as stream, ProcessPoolExecutor(
    8, initializer=_init, initargs=(parse,),
  ) as pool:
    for ex in pool.map(_convert, items, chunksize=16):
      if ex is not None:
        print(json.dumps(ex, ensure_ascii=False), file=stream)
        written += 1
  print(f"{agent}: {written}/{len(items)} -> {out}", flush=True)
