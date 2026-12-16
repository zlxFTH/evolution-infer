from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.bench_vllm_ar import run_bench

def main():
  run_bench(
    ROOT / "results/bench_vllm_ar_ngram3_5.json",
    {
      "method": "ngram",
      "prompt_lookup_min": 3,
      "prompt_lookup_max": 5,
      "num_speculative_tokens": 8,
    },
  )

if __name__ == "__main__":
  main()
