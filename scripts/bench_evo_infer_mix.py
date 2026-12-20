from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.bench_evo_infer_ar import run_bench

def main():
  run_bench(
    ROOT / "results/bench_evo_infer_mix.json",
    spec_overrides={
      "mode": "mix",
      "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
      "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
      "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
      "router_ckpt": str(ROOT / "checkpoints/mix_router_joint5_mix_12d.pt"),
    },
  )

if __name__ == "__main__":
  main()
