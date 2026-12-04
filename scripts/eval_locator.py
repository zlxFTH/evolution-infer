import argparse
import json
import sys
from collections import Counter
from itertools import repeat
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.copy_locator import VERSION_CHOICES, create_locator, get_loss_fn
from evo_infer.copy_locator.cache import HiddenExtractor, cache_features
from evo_infer.copy_locator.train import evaluation_counts, load_hidden
from scripts.eval_common import DOMAINS, parse_locator_pairs, read_rows

def evaluate_locator(
  locator, validation, version, anchors_per_row=32, *, loss_fn=None,
):
  """Return per-domain and micro-averaged metrics; empty ratios are null."""
  if loss_fn is None:
    loss_fn = get_loss_fn(version)
  totals = evaluation_counts(
    locator, validation, loss_fn, anchors_per_row,
    track_start_block=version == "v1",
  )
  overall = Counter()
  for counts in totals.values():
    overall.update(counts)
  by_domain = {domain: totals.get(domain, Counter()) for domain in DOMAINS}
  by_domain.update(totals)
  by_domain["overall"] = overall

  ratios = {
    "test_loss": ("loss", "anchors"),
    "recall": ("covered", "positive"),
    "prefix_match": ("matched", "proposed"),
    "fp_rate": ("false_positive", "negative"),
    "oracle_l_end_exact": ("end_exact", "positive"),
    "end_long": ("end_long", "positive"),
  }
  if version == "v1":
    ratios["start_block_hit"] = ("block_hit", "positive")
  return {
    domain: {
      key: c[n] / c[d] if c[d] else None
      for key, (n, d) in ratios.items()
    }
    for domain, c in by_domain.items()
  }

def main():
  parser = argparse.ArgumentParser(description="Offline CopyLocator metrics")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/unified/test.jsonl",
  )
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--cache", type=Path, default=None, help="Opt into disk-cached features.",
  )
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--pairs", nargs="+", metavar="VERSION=CHECKPOINT")
  group.add_argument("--versions", nargs="+", choices=VERSION_CHOICES)
  parser.add_argument("--checkpoints", nargs="+", type=Path)
  parser.add_argument("--anchors", type=int, default=100)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.anchors < 1:
    parser.error("--anchors must be positive")
  if args.versions is not None:
    if len(args.versions) != len(args.checkpoints or ()):
      parser.error("--versions and --checkpoints must have the same length")
    pairs = [f"{v}={p}" for v, p in zip(args.versions, args.checkpoints)]
  else:
    if args.checkpoints is not None:
      parser.error("--checkpoints requires --versions")
    pairs = args.pairs
  checkpoints = parse_locator_pairs(parser, pairs)

  rows = list(read_rows(args.data))
  if not rows:
    parser.error("--data must contain at least one row")
  if args.cache is None:
    extractor = HiddenExtractor(args.model)
    validation = list(zip(rows, repeat(extractor)))
    d_model = extractor.d_model
  else:
    paths = cache_features(rows, args.model, args.cache)
    validation = list(zip(rows, paths))
    d_model = load_hidden(paths[0])[0].size(-1)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  summary = {}
  for version, path in checkpoints.items():
    locator = create_locator(version, d_model=d_model).to(device)
    locator.load_state_dict(
      torch.load(path, map_location="cpu", weights_only=True),
    )
    metrics = evaluate_locator(locator, validation, version, args.anchors)
    summary[version] = metrics
    del locator
    for domain, values in metrics.items():
      fields = " ".join(
        f"{key}={value:.6f}" if value is not None else f"{key}=-"
        for key, value in values.items()
      )
      print(f"{version} {domain}: {fields}", flush=True)

  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("w", encoding="utf-8") as stream:
    json.dump(summary, stream, indent=2, allow_nan=False)
    stream.write("\n")

if __name__ == "__main__":
  main()
