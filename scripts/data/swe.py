import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path

from dp import annotate_turns

ROOT = Path(__file__).resolve().parents[2]
MODEL = str(ROOT / "model/qwen")
REPO_ID = "SALT-NLP/SWE-chat"

def _session_paths(agent_name, metadata, limit):
  from pyarrow.parquet import read_table

  rows = read_table(
    metadata, columns=["session_id", "agent", "transcript_path"],
  ).to_pylist()
  sessions = [
    (row["session_id"], row["transcript_path"]) for row in rows
    if row["agent"] == agent_name and row["transcript_path"]
  ]
  return sessions[:limit] if limit and limit > 0 else sessions

def download_agent_raw(agent_name, raw_dir, limit=None, workers=16):
  from huggingface_hub import hf_hub_download

  raw_dir = Path(raw_dir)
  metadata = hf_hub_download(
    REPO_ID, "sessions.parquet", repo_type="dataset",
    local_dir=raw_dir / "meta",
  )
  sessions = _session_paths(agent_name, metadata, limit)
  missing = dict.fromkeys(
    p for _, p in sessions if not (raw_dir / p).is_file()
  )
  download = partial(
    hf_hub_download, REPO_ID, repo_type="dataset", local_dir=raw_dir,
  )
  print(
    f"{agent_name}: downloading {len(missing)}/{len(sessions)} logs",
    flush=True,
  )
  with ThreadPoolExecutor(max_workers=workers) as pool:
    for _ in pool.map(download, missing):
      pass
  return [(sid, raw_dir / path) for sid, path in sessions]

def read_jsonl(path):
  with Path(path).open(encoding="utf-8") as src:
    for line in src:
      if line.strip():
        yield json.loads(line)

def assistant_message(messages):
  if not messages or messages[-1]["role"] != "assistant":
    messages.append({
      "role": "assistant", "thinking": "", "content": "", "tool_calls": [],
    })
  return messages[-1]

def append_text(message, key, text):
  if text:
    message[key] = "\n".join(filter(None, (message[key], text)))

def _tool_arguments(args):
  if isinstance(args, dict):
    return args
  if not args:
    return {}
  try:
    parsed = json.loads(args)
  except json.JSONDecodeError:
    parsed = None
  return parsed if isinstance(parsed, dict) else {"input": args}

def build_session(session_id, messages, tokenizer):
  history, pending, turns = [], [], []
  previous = ""
  has_user = False
  # Medium effort avoids injecting/removing a system preamble between turns.
  render = partial(
    tokenizer.apply_chat_template, tokenize=False,
    preserve_thinking=True, reasoning_effort="medium",
  )
  for msg in messages:
    role = msg["role"]
    if role != "assistant":
      if role == "tool":
        if has_user:
          pending.append(msg)
      elif msg["content"].strip():
        has_user |= role == "user"
        pending.append(msg)
      continue
    thinking, content = msg["thinking"].strip(), msg["content"].strip()
    calls = msg["tool_calls"]
    if not has_user or not pending or not (thinking or content or calls):
      continue
    history.extend(pending)
    pending.clear()
    prefix = render(
      history, add_generation_prompt=True, enable_thinking=bool(thinking),
    )
    history.append({
      "role": "assistant", "content": content, "reasoning_content": thinking,
      "tool_calls": [
        dict(c, arguments=_tool_arguments(c["arguments"])) for c in calls
      ],
    })
    full = render(
      history, add_generation_prompt=False, enable_thinking=bool(thinking),
    )
    # Qwen inserts a newline between the reasoning text and its closing tag.
    cot = f"{thinking}\n</think>\n\n" if thinking else ""
    if not prefix.startswith(previous) or not full.startswith(prefix + cot):
      raise ValueError(f"{session_id}: chat template prefix mismatch")
    turns.append({
      "prompt": prefix[len(previous):],
      "cot": cot,
      "output": full[len(prefix) + len(cot):],
    })
    previous = full
  if not turns:
    return None

  for turn in turns:
    for field in ("prompt", "cot", "output"):
      turn[f"{field}_ids"] = tokenizer.encode(
        turn[field], add_special_tokens=False,
      )
  annotate_turns(turns)
  return {"id": session_id, "turns": turns}

def _init_worker(model, parse_fn):
  from transformers import AutoTokenizer

  global _tokenizer, _parse_fn
  _tokenizer = AutoTokenizer.from_pretrained(model)
  _parse_fn = parse_fn

def _convert(item):
  sid, path = item
  return build_session(sid, _parse_fn(path), _tokenizer)

def run_cli(agent_name, parse_fn, default_out):
  parser = argparse.ArgumentParser(description=f"Convert SWE-chat {agent_name}")
  parser.add_argument("--raw-dir", type=Path, default=ROOT / "tmp/swe_chat")
  parser.add_argument(
    "--out", type=Path, default=ROOT / "data/swe_chat" / default_out,
  )
  parser.add_argument("--model", default=MODEL)
  parser.add_argument("--limit", type=int, default=0)
  parser.add_argument("--download-workers", type=int, default=16)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--skip-download", action="store_true")
  args = parser.parse_args()

  if args.skip_download:
    metadata = args.raw_dir / "meta/sessions.parquet"
    sessions = _session_paths(agent_name, metadata, args.limit)
    items = [(sid, args.raw_dir / p) for sid, p in sessions]
    items = [(sid, p) for sid, p in items if p.is_file()]
    print(
      f"{agent_name}: {len(sessions) - len(items)} local logs missing",
      flush=True,
    )
  else:
    items = download_agent_raw(
      agent_name, args.raw_dir, args.limit, args.download_workers,
    )

  total = len(items)
  print(f"{agent_name}: converting {total} logs to {args.out}", flush=True)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  done = written = turns = 0
  with args.out.open("w", encoding="utf-8") as out, ProcessPoolExecutor(
    max_workers=args.workers, initializer=_init_worker,
    initargs=(args.model, parse_fn),
  ) as pool:
    items = iter(items)
    while batch := list(islice(items, 4 * args.workers)):
      for session in pool.map(_convert, batch):
        done += 1
        if session is not None:
          print(json.dumps(session, ensure_ascii=False), file=out)
          written += 1
          turns += len(session["turns"])
        if done % 100 == 0:
          print(f"{agent_name}: {done}/{total} logs processed", flush=True)
  print(
    f"{agent_name}: {written}/{total} sessions, {turns} turns, "
    f"{total - written} skipped -> {args.out}", flush=True,
  )
