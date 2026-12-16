from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.bench_evo_infer_ar import run_bench

def main():
  run_bench(
    ROOT / "results/bench_evo_infer_ngram5_16.json",
    {
      "mode": "ngram",
      "ngram_size": 5,
      "ngram_draft": 16,
    },
  )

if __name__ == "__main__":
  main()
