from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.bench_evo_infer_ar import run_bench

def main():
  run_bench(
    ROOT / "results/bench_evo_infer_copy_locator_dspark.json",
    spec_overrides={
      "mode": "copy_locator+dspark",
      "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
      "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
      "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
    },
  )

if __name__ == "__main__":
  main()
