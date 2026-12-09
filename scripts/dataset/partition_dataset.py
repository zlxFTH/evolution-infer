import argparse
from collections import defaultdict
import json
from pathlib import Path

ROOT        = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
SOURCES     = (
  ("copygen", None),
  ("codex", "codex"),
  ("claude", "claude"),
  ("chatgpt", "chatgpt"),
  ("dspark", "dspark"),
)

def _prompt_len(row):
  turn = row["turns"][0] if "turns" in row else row
  return len(turn["prompt_ids"])

def _total_tokens(row):
  turns = row["turns"] if "turns" in row else [row]
  return sum(
    len(t[k]) for t in turns for k in ("prompt_ids", "cot_ids", "output_ids")
  )

def partition_file(path, fixed_dom):
  rows = [
    json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
  ]
  by_dom = defaultdict(list)
  for idx, row in enumerate(rows):
    dom = row["domain"] if fixed_dom is None else fixed_dom
    by_dom[dom].append(idx)

  stats = {}
  for dom, indices in by_dom.items():
    indices.sort(key=lambda i: (_prompt_len(rows[i]), i))
    s_cnt, s_tok = [0, 0], [0, 0]
    for k, idx in enumerate(indices):
      # 两两一组按蛇形 (0, 1, 1, 0) 分配，保证两份长度分布与缓存体积几乎完全一致
      shard = ((k // 2) + (k % 2)) % 2
      rows[idx]["shard"] = shard
      s_cnt[shard] += 1
      s_tok[shard] += max(_total_tokens(rows[idx]) - 1, 0)
    stats[dom] = (s_cnt, s_tok)

  tmp = path.with_suffix(".jsonl.tmp")
  with tmp.open("w", encoding="utf-8") as out:
    for row in rows:
      out.write(json.dumps(row, ensure_ascii=False) + "\n")
  tmp.replace(path)
  return stats

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  args = p.parse_args()

  tot_cnt, tot_tok = [0, 0], [0, 0]
  print(
    f"{'Domain':<20s} | {'Shard0 (rows/GB)':>18s} | {'Shard1 (rows/GB)':>18s}",
  )
  print("-" * 64)
  for folder, fixed_dom in SOURCES:
    path = args.dataset / folder / "train.jsonl"
    if not path.is_file():
      continue
    for dom, (cnt, tok) in sorted(partition_file(path, fixed_dom).items()):
      gb0   = tok[0] * 4 * 5120 * 2 / (1024 ** 3)
      gb1   = tok[1] * 4 * 5120 * 2 / (1024 ** 3)
      label = f"copygen/{dom}" if fixed_dom is None else dom
      print(
        f"{label:<20s} | {cnt[0]:5d} / {gb0:6.1f} GB | "
        f"{cnt[1]:5d} / {gb1:6.1f} GB",
      )
      for s in (0, 1):
        tot_cnt[s] += cnt[s]
        tot_tok[s] += tok[s]
  gb0 = tot_tok[0] * 4 * 5120 * 2 / (1024 ** 3)
  gb1 = tot_tok[1] * 4 * 5120 * 2 / (1024 ** 3)
  print("-" * 64)
  print(
    f"{'Overall':<20s} | {tot_cnt[0]:5d} / {gb0:6.1f} GB | "
    f"{tot_cnt[1]:5d} / {gb1:6.1f} GB",
  )

if __name__ == "__main__":
  main()
