from collections import Counter, defaultdict
import random

import torch

from evo_infer.params import Model, Params
from evo_infer.r_locator import RLocator
from ..utils.common import ROOT
from ..utils.data import (
  LocatorDataset, build_labels, positive_labels, prepare_splits,
)
from ..utils.features import encode_inputs, gpu_autocast, locator_device
from ..utils.runner import (
  backward_chunks, build_parser, print_val_loss, run_training,
)

VAL_SEED = 17

def backward_r(locator, x, labels, n_pos, batch_size, q):
  return backward_chunks(
    x, q, labels, n_pos, batch_size,
    lambda f, y, qc, _: {"end": locator.loss(f, y, qc)},
  )

def RDataset(items, min_copy, labels_per_row, seed):
  return LocatorDataset(
    items, min_copy, labels_per_row, seed, positive_only=True,
  )

@torch.no_grad()
def eval_r(locator, validation, labels_per_row=32):
  locator.eval()

  rng      = random.Random(VAL_SEED)
  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  totals   = defaultdict(Counter)

  for row, source in validation:
    tokens, labels = build_labels(row, rng, labels_per_row, min_copy)
    positives      = positive_labels(labels)
    if not positives:
      continue

    x, q_all = encode_inputs(locator, source, tokens, positives)
    counts   = totals[row.get("domain", "data")]
    counts["labels"]   += len(positives)
    counts["positive"] += len(positives)

    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(positives):
        end = locator.locate(x[:t], l, q_all[i : i + 1])
        counts["end_exact"] += end == r
        counts["end_long"]  += end > r
      counts["loss"] += locator.loss(x, positives, q_all).item()

  return totals

def validate_r(locator, validation, labels_per_row=32):
  totals = eval_r(locator, validation, labels_per_row)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} end_exact={c['end_exact']}/{c['positive']} "
      f"end_long={c['end_long']}/{c['positive']}",
      flush=True,
    )
  return print_val_loss(totals)

def main():
  args = build_parser(ROOT / "checkpoints/r_locator.pt").parse_args()
  train, validation, d_model = prepare_splits(args)

  params  = Params(model=Model(hidden_size=d_model))
  locator = RLocator(params).cuda()

  def step(item, x, q, n, bs):
    return backward_r(locator, x, item["labels"], n, bs, q)

  run_training(
    locator, train, validation, args, step, validate_r,
    min_copy=params.spec.min_copy,
    batch_limit=params.r_locator.label_batch_size,
    positive_only=True,
  )

if __name__ == "__main__":
  main()
