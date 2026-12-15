import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch

from evo_infer.params import Model, Params
from evo_infer.r_locator import RLocator
from scripts.build_cache import DATASET_DIR, build_cache, load_split_rows
from scripts.finetune_r_locator_v1 import _print_delta
from scripts.train_r_locator import _print_eval, eval_split
from train.utils.common import CACHE_DIR, save_report

def _resolve_threshold(args, params):
  if args.threshold is not None:
    return args.threshold
  if args.ft_report.is_file():
    rep = json.loads(args.ft_report.read_text(encoding="utf-8"))
    ep  = rep["best_epoch"]
    if ep > 0:
      return rep["val_epochs"][ep - 1]["best_threshold"]
  return params.r_locator.stop_threshold

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--ckpt", type=Path, default=ROOT / "checkpoints/r_locator_ft_v2.pt",
  )
  p.add_argument("--split", default="test", choices=("valid", "test"))
  p.add_argument("--threshold", type=float)
  p.add_argument(
    "--ft-report", type=Path,
    default=ROOT / "results/finetune_r_locator_v2_report.json",
  )
  p.add_argument(
    "--baseline", type=Path,
    default=ROOT / "results/train_r_locator_report.json",
  )
  p.add_argument(
    "--output", type=Path,
    default=ROOT / "results/eval_r_locator_ft_v2_report.json",
  )
  p.add_argument("--limit", type=int)
  args = p.parse_args()

  assert args.ckpt.is_file(), f"missing checkpoint: {args.ckpt}"

  rows = load_split_rows(args.dataset, args.split, limit=args.limit)
  assert rows, f"empty split: {args.split}"

  items, d_model = build_cache(rows, args.model, args.cache, args.split)
  params         = Params(model=Model(hidden_size=d_model))
  threshold      = _resolve_threshold(args, params)
  cost_ratio     = params.scheduler.max_seqs * params.spec.verify_cost
  params.r_locator.stop_threshold = threshold

  locator = RLocator(params).cuda().bfloat16().eval()
  locator.load_state_dict(
    torch.load(args.ckpt, map_location="cpu", weights_only=True),
  )
  locator.prepare()

  res = eval_split(locator, items, cost_ratio, measure_latency=True)
  _print_eval(
    f"{args.ckpt.stem} {args.split.upper()} (p={threshold:.2f}, BF16)", res,
  )

  if args.baseline.is_file():
    base = json.loads(args.baseline.read_text(encoding="utf-8")).get(args.split)
    if base:
      _print_delta(f"{args.split} {args.ckpt.stem}", base, res, cost_ratio)

  report = {
    "config": {
      "ckpt":       str(args.ckpt),
      "split":      args.split,
      "threshold":  threshold,
      "cost_ratio": cost_ratio,
    },
    args.split: res,
  }
  save_report(args.output, report)
  print(f"saved {args.output}", flush=True)

if __name__ == "__main__":
  main()
