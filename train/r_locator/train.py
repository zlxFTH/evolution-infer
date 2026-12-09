from collections import Counter, defaultdict
import random

import torch

from evo_infer.params import Model, Params
from evo_infer.r_locator import RLocator
from ..locator_common import (
  LocatorDataset, backward_chunks, build_labels, build_parser, gpu_autocast,
  load_hidden, load_query, load_x, positive_labels, prepare_splits,
  print_val_loss, run_training,
)
from ..utils import ROOT

def backward_r(locator, x, labels, n_pos, batch_size, q):
  return backward_chunks(
    x, q, labels, n_pos, batch_size,
    lambda f, y, qc, _: locator.loss(f, y, qc),
  )

def RDataset(items, min_copy, labels_per_row, seed):
  return LocatorDataset(
    items, min_copy, labels_per_row, seed, positive_only=True,
  )

@torch.no_grad()
def eval_r(locator, validation, labels_per_row=32):
  locator.eval()
  rng = random.Random(17)
  totals = defaultdict(Counter)
  for row, source in validation:
    min_copy = locator.params.spec.min_copy
    tokens, labels = build_labels(row, rng, labels_per_row, min_copy)
    positives = positive_labels(labels)
    if not positives:
      continue
    counts = totals[row.get("domain", "data")]
    last = max(t for t, _, _ in positives)
    dev = locator.src_encoder.out_norm.weight.device
    hidden = load_hidden(source, tokens[:last])
    with gpu_autocast(dev):
      x = load_x(locator, hidden, last)
      q_all = load_query(locator, hidden, positives)
    del hidden
    counts["labels"] += len(positives)
    counts["positive"] += len(positives)
    with gpu_autocast(dev):
      for idx, (t, l, r) in enumerate(positives):
        end = locator.locate(x[:t], l, q_all[idx : idx + 1])
        counts["end_exact"] += end == r
        counts["end_long"] += end > r
      losses = locator.loss(x, positives, q_all)
    counts["loss"] += sum(v.item() for v in losses.values())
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
  locator = RLocator(Params(model=Model(hidden_size=d_model))).cuda()

  def step(item, x, q, n, bs):
    return backward_r(locator, x, item["labels"], n, bs, q=q)

  run_training(
    locator, train, validation, args, step, validate_r, positive_only=True,
  )

if __name__ == "__main__":
  main()
