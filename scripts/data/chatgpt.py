import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from swe import MODEL, ROOT, build

RAW_DIR = ROOT / "tmp/wildchat"
DATA_DIR = ROOT / "data/wildchat"
REPO_ID = "allenai/WildChat-1M"
SHARDS = 14

def parse_conv(conv):
  msgs = []
  for m in conv:
    role, content = m["role"], m["content"]
    if role == "user":
      msgs.append({"role": "user", "content": content})
    elif role == "assistant":
      msgs.append({
        "role": "assistant", "thinking": "", "content": content,
        "tool_calls": [],
      })
  return msgs

def iter_rows(limit=0):
  from huggingface_hub import hf_hub_download
  from pyarrow.parquet import read_table

  start = kept = 0
  cols = ["conversation_hash", "conversation", "toxic", "redacted"]
  for i in range(SHARDS):
    name = f"data/train-{i:05d}-of-{SHARDS:05d}.parquet"
    p = hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=RAW_DIR)
    t = read_table(p, columns=cols)
    for idx, (h, conv, toxic, redacted) in enumerate(zip(*t.columns), start):
      if toxic.as_py() or redacted.as_py():
        continue
      h, conv = h.as_py(), conv.as_py()
      yield f"{idx}_{h[:12]}", parse_conv(conv)
      kept += 1
      if 0 < limit <= kept:
        return
    start += t.num_rows

def _init():
  from transformers import AutoTokenizer

  global _tok
  _tok = AutoTokenizer.from_pretrained(MODEL)

def _convert(item):
  sid, msgs = item
  return build(sid, msgs, _tok)

def run(out_name="chatgpt.jsonl", limit=0):
  p = DATA_DIR / out_name
  p.parent.mkdir(parents=True, exist_ok=True)
  n = written = turns = 0
  rows = iter_rows(limit)
  with p.open("w", encoding="utf-8") as f, ProcessPoolExecutor(
    8, initializer=_init,
  ) as pool:
    # 分批提交，避免 map 一次耗尽生成器。
    while batch := list(islice(rows, 256)):
      for ex in pool.map(_convert, batch, chunksize=8):
        n += 1
        if ex is not None:
          print(json.dumps(ex, ensure_ascii=False), file=f)
          written += 1
          turns += len(ex["turns"])
        if n % 1000 == 0:
          print(f"wildchat: {n} rows processed", flush=True)
  print(
    f"wildchat: {written}/{n} sessions, {turns} turns, "
    f"{n - written} skipped -> {p}", flush=True,
  )

if __name__ == "__main__":
  run()
