import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/copygen"
DATA_DIR = ROOT / "data/copygen"
DOMAINS = ("code", "contract", "literature", "random_sequence")

def main():
  out = DATA_DIR / "copygen.jsonl"
  out.parent.mkdir(parents=True, exist_ok=True)
  written = 0
  with out.open("w", encoding="utf-8") as stream:
    for dom in DOMAINS:
      for split in ("train", "test"):
        src = RAW_DIR / f"copygen_{split}_{dom}.jsonl"
        if not src.is_file():
          raise FileNotFoundError(f"missing {src}")
        with src.open(encoding="utf-8") as raw:
          for line in raw:
            row = json.loads(line)
            prompt = f"{row['context']}\n\n{row['instruction']}".strip()
            ex = {
              "id": f"{split}:{row['task_id']}",
              "domain": dom,
              "split": split,
              "messages": [{"role": "user", "content": prompt}],
            }
            print(json.dumps(ex, ensure_ascii=False), file=stream)
            written += 1
  print(f"copygen: {written} -> {out}", flush=True)

if __name__ == "__main__":
  main()
