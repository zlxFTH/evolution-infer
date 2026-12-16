from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.bench_vllm_ar import run_bench

def main():
  run_bench(
    ROOT / "results/bench_vllm_ar_suffix.json",
    {
      "method": "suffix",
      "suffix_decoding_max_cached_requests": 0,
    },
  )

if __name__ == "__main__":
  main()
