import argparse
import json
import random
import sys
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
MAX_TOKENS = 16384
TOKEN_KEYS = ("prompt_ids", "cot_ids", "output_ids")
COPYGEN_DOMAINS = ("code", "contract", "literature", "random_sequence")
SPLITS = ("train", "valid", "test")
CHAT_SOURCES = {
  "claude": ("swe_chat/claude.jsonl", (850, 100, 100)),
  "codex": ("swe_chat/codex.jsonl", (850, 100, 100)),
  "wildchat": ("wildchat/chatgpt.jsonl", (1700, 200, 200)),
}

def normalize(row, domain):
  turns = row["turns"] if "turns" in row else [row]
  kept, size, generated = [], 0, 0
  for turn in turns:
    prompt, cot, output = (len(turn[key]) for key in TOKEN_KEYS)
    if size + prompt + cot + output > MAX_TOKENS:
      break
    size += prompt + cot + output
    generated += cot + output
    kept.append(turn)
  if not generated:
    return None
  row = dict(row, domain=domain)
  if "turns" in row:
    row["turns"] = kept
  for key in ("id", "task_id", "session_id", "conversation_hash"):
    value = row.get(key)
    if value is not None and str(value).strip():
      row["id"] = str(value).strip()
      break
  else:
    tokens = [[turn[key] for key in TOKEN_KEYS] for turn in kept]
    payload = json.dumps(tokens, separators=(",", ":")).encode("utf-8")
    row["id"] = "sha256:" + sha256(payload).hexdigest()
  return row, size

def index_rows(path, domain, seen):
  # Keep offsets instead of holding the full processed chat corpus in memory.
  offsets = {}
  if not path.is_file():
    print(f"warning: missing input {path}", file=sys.stderr, flush=True)
    return offsets
  with path.open("rb") as stream:
    while True:
      offset = stream.tell()
      line = stream.readline()
      if not line:
        break
      if not line.strip():
        continue
      normalized = normalize(json.loads(line), domain)
      if normalized is not None:
        row, _ = normalized
        sid = row["id"]
        if sid not in seen:
          offsets[sid] = offset
          seen.add(sid)
  return offsets

def write_rows(path, domain, offsets, partitions, writers, stats):
  if not offsets:
    return
  with path.open("rb") as stream:
    for split, ids in partitions.items():
      for sid in ids:
        stream.seek(offsets[sid])
        row, size = normalize(json.loads(stream.readline()), domain)
        stats[split][domain, sid] = size
        print(json.dumps(row, ensure_ascii=False), file=writers[split])

def shuffled_ids(offsets, rng):
  ids = sorted(offsets)
  rng.shuffle(ids)
  return ids

def build_splits(data):
  output = data / "unified"
  output.mkdir(parents=True, exist_ok=True)
  seen = set()
  rng = random.Random(42)
  stats = {split: {} for split in SPLITS}
  with ExitStack() as stack:
    writers = {
      split: stack.enter_context(
        (output / f"{split}.jsonl").open("w", encoding="utf-8"),
      ) for split in SPLITS
    }
    # The official CopyGen test sets take priority over any other source.
    for domain in COPYGEN_DOMAINS:
      path = data / f"copygen_test_{domain}.jsonl"
      offsets = index_rows(path, domain, seen)
      write_rows(path, domain, offsets, {"test": offsets}, writers, stats)
    for domain in COPYGEN_DOMAINS:
      path = data / f"copygen_train_{domain}.jsonl"
      offsets = index_rows(path, domain, seen)
      ids = shuffled_ids(offsets, rng)
      n_valid = min(round(len(ids) * 0.1), 60)
      partitions = {
        "valid": ids[:n_valid], "train": ids[n_valid : n_valid + 450],
      }
      write_rows(path, domain, offsets, partitions, writers, stats)
    for domain, (name, caps) in CHAT_SOURCES.items():
      path = data / name
      offsets = index_rows(path, domain, seen)
      ids = shuffled_ids(offsets, rng)
      train_end, valid_end = len(ids) * 8 // 10, len(ids) * 9 // 10
      limits = (0, train_end, valid_end, len(ids))
      partitions = {
        split: ids[lo : min(hi, lo + cap)]
        for split, lo, hi, cap in zip(SPLITS, limits, limits[1:], caps)
      }
      write_rows(path, domain, offsets, partitions, writers, stats)

  for first, second in combinations(SPLITS, 2):
    if stats[first].keys() & stats[second].keys():
      raise ValueError(f"ID leakage between {first} and {second}")
  for domain in (*COPYGEN_DOMAINS, *CHAT_SOURCES):
    for split in SPLITS:
      lengths = [n for (d, _), n in stats[split].items() if d == domain]
      middle = median(lengths) if lengths else "-"
      longest = max(lengths) if lengths else "-"
      print(
        f"{domain} {split}: n={len(lengths)} median={middle} max={longest}",
        flush=True,
      )

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
  build_splits(parser.parse_args().data_dir)

if __name__ == "__main__":
  main()
