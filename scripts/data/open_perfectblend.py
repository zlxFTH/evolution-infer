import argparse
import json
from pathlib import Path

from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/open_perfectblend"
DATA_DIR = ROOT / "data/open_perfectblend"
SHARDS = 6
ROLES = {
  "system": "system",
  "human": "user",
  "user": "user",
  "gpt": "assistant",
  "assistant": "assistant",
}

def clean_conv(conv):
  msgs, has_user = [], False
  for turn in conv:
    role = ROLES.get(turn.get("from", ""))
    content = turn.get("value") or ""
    if not role or not content.strip():
      continue
    if role == "user":
      has_user = True
    elif role == "assistant" and not has_user:
      continue
    msgs.append({"role": role, "content": content})
  return msgs if has_user else []

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--limit", type=int, default=0)
  args = parser.parse_args()

  out = DATA_DIR / "open_perfectblend.jsonl"
  out.parent.mkdir(parents=True, exist_ok=True)
  start = written = 0
  with out.open("w", encoding="utf-8") as stream:
    for i in range(SHARDS):
      path = RAW_DIR / f"data/train-{i:05d}-of-{SHARDS:05d}.parquet"
      if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
      table = read_table(path, columns=["conversations", "source"])
      for idx, (conv, src) in enumerate(zip(*table.columns), start):
        msgs = clean_conv(conv.as_py())
        if not msgs:
          continue
        row = {
          "id": str(idx),
          "domain": "open_perfectblend",
          "source": src.as_py() or "",
          "messages": msgs,
        }
        print(json.dumps(row, ensure_ascii=False), file=stream)
        written += 1
        if 0 < args.limit <= written:
          print(f"open_perfectblend: {written} -> {out}", flush=True)
          return
      start += table.num_rows
  print(f"open_perfectblend: {written} -> {out}", flush=True)

if __name__ == "__main__":
  main()
