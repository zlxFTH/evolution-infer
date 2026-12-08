from collections import Counter, defaultdict
import random

import torch

from evo_infer.common.encoder import Anchors
from evo_infer.r_locator import (
  EARLY_STOP_EPS, MAX_TRAIN_LEN, MIN_COPY, N_HEADS, RLocator, SCAN_CHUNK,
)
from ..locator_common import (
  LocatorDataset, backward_chunks, build_parser, gpu_autocast, load_hidden,
  load_query, load_x, positive_anchors, prepare_splits, print_val_loss,
  run_training, sample_anchors,
)
from ..utils import ROOT

def backward_r(locator, x, anchors, n_pos, batch_size, q=None):
  return backward_chunks(
    x, q, anchors, n_pos, batch_size,
    lambda f, a, qc, _: locator.loss(f, a, qc),
  )

def RDataset(items, min_copy, anchors_per_row, seed):
  return LocatorDataset(
    items, min_copy, anchors_per_row, seed, positive_only=True,
  )

@torch.no_grad()
def eval_r(locator, validation, anchors_per_row=32):
  locator.eval()
  rng = random.Random(17)
  totals = defaultdict(Counter)
  for row, source in validation:
    tokens, anchors = sample_anchors(
      row, rng, anchors_per_row, locator.min_copy,
    )
    positives = positive_anchors(anchors)
    if not positives:
      continue
    counts = totals[row.get("domain", "data")]
    last = max(t for t, _, _ in positives)
    dev = locator.out_norm.weight.device
    hidden = load_hidden(source, tokens[:last])
    with gpu_autocast(dev):
      x = load_x(locator, hidden, last)
      q_all = load_query(locator, hidden, positives)
    del hidden
    counts["anchors"] += len(positives)
    counts["positive"] += len(positives)
    with gpu_autocast(dev):
      for i in range(0, len(positives), 8):
        chunk = positives[i : i + 8]
        visible, left, right = Anchors(x, chunk).ends()
        q = None if q_all is None else q_all[i : i + 8]
        ends = locator.predict_end(x, visible, left, q)
        counts["end_exact"] += (ends == right).sum().item()
        counts["end_long"] += (ends > right).sum().item()
      losses = locator.loss(x, positives, q_all)
    counts["loss"] += sum(v.item() for v in losses.values())
  return totals

def validate_r(locator, validation, anchors_per_row=32):
  totals = eval_r(locator, validation, anchors_per_row)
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
  locator = RLocator(
    d_model=d_model, d=512, min_copy=MIN_COPY, max_train_len=MAX_TRAIN_LEN,
    scan_chunk=SCAN_CHUNK, early_stop_eps=EARLY_STOP_EPS, n_heads=N_HEADS,
  ).cuda()

  def step(item, x, q, n, bs):
    return backward_r(locator, x, item["anchors"], n, bs, q=q)

  run_training(
    locator, train, validation, args, step, validate_r, positive_only=True,
  )

if __name__ == "__main__":
  main()
