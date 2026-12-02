import argparse
import json
from pathlib import Path

from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/wildchat"
DATA_DIR = ROOT / "data/wildchat"
SHARDS = 14

def clean_conv(conv):
  msgs, has_user = [], False
  for msg in conv:
    role, content = msg["role"], msg["content"]
    if not content or not content.strip():
      continue
    if role == "user":
      has_user = True
    elif role != "assistant" or not has_user:
      continue
    msgs.append({"role": role, "content": content})
  return msgs if has_user else []

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--limit", type=int, default=0)
  args = parser.parse_args()

  out = DATA_DIR / "wildchat.jsonl"
  out.parent.mkdir(parents=True, exist_ok=True)
  cols = ["conversation_hash", "conversation", "toxic", "redacted"]
  start = written = 0
  with out.open("w", encoding="utf-8") as stream:
    for i in range(SHARDS):
      path = RAW_DIR / f"data/train-{i:05d}-of-{SHARDS:05d}.parquet"
      if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
      table = read_table(path, columns=cols)
      for idx, (h, conv, toxic, redacted) in enumerate(
        zip(*table.columns), start,
      ):
        if toxic.as_py() or redacted.as_py():
          continue
        msgs = clean_conv(conv.as_py())
        if not msgs:
          continue
        row = {
          "id": f"{idx}_{h.as_py()[:12]}",
          "domain": "wildchat",
          "messages": msgs,
        }
        print(json.dumps(row, ensure_ascii=False), file=stream)
        written += 1
        if 0 < args.limit <= written:
          print(f"wildchat: {written} -> {out}", flush=True)
          return
      start += table.num_rows
  print(f"wildchat: {written} -> {out}", flush=True)

if __name__ == "__main__":
  main()
