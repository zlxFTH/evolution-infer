from collections import Counter, defaultdict

import torch

from evo_infer.params import Model, Params
from evo_infer.r_locator import RLocator
from ..utils.common import ROOT, SEED
from ..utils.data import LocatorDataset, prepare_splits
from ..utils.features import (
  encode_inputs, gpu_autocast, locator_device, prefetch_items, row_turns,
)
from ..utils.runner import (
  backward_chunks, build_parser, print_val_loss, run_training,
)

def r_labels(row, min_copy):
  tokens, labels = [], []
  for turn in row_turns(row):
    for seg, key in enumerate(("prompt", "cot", "output")):
      offset, ids = len(tokens), turn[f"{key}_ids"]
      tokens.extend(ids)
      if not seg:
        continue
      for i, l, r in turn.get(f"copy_{key}", ()):
        start, size = offset + i, r - l
        if size < min_copy:
          continue
        labels.append((start, l, r))
        mid = min(size // 2, size - min_copy)
        if mid > 0:
          labels.append((start + mid, l + mid, r))
  return tokens, labels

def make_r_item(min_copy):
  def build(row, _rng):
    tokens, labels = r_labels(row, min_copy)
    return {"tokens": tokens, "labels": labels} if labels else None

  return build

def RDataset(items, min_copy, seed=SEED):
  return LocatorDataset(items, make_r_item(min_copy), seed)

def backward_r(locator, x, labels, num_pos, batch_size, q):
  return backward_chunks(
    x, q, labels, num_pos, batch_size,
    lambda f, y, qc, _: {"end": locator.loss(f, y, qc)},
  )

@torch.no_grad()
def eval_r(locator, validation):
  locator.eval()

  min_copy = locator.params.spec.min_copy
  dev      = locator_device(locator)
  totals   = defaultdict(Counter)

  for row, source in prefetch_items(validation):
    tokens, labels = r_labels(row, min_copy)
    if not labels:
      continue

    x, q_all = encode_inputs(locator, source, tokens, labels)
    counts   = totals[row.get("domain", "data")]
    counts["labels"] += len(labels)

    with gpu_autocast(dev):
      for i, (t, l, r) in enumerate(labels):
        end = locator.locate(x[:t], l, q_all[i : i + 1])
        counts["end_exact"] += end == r
        counts["end_long"]  += end > r
      counts["loss"] += locator.loss(x, labels, q_all).item()

  return totals

def validate_r(locator, validation):
  totals = eval_r(locator, validation)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} end_exact={c['end_exact']}/{c['labels']} "
      f"end_long={c['end_long']}/{c['labels']}",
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
    locator, train, validation, args, make_r_item(params.spec.min_copy),
    step, validate_r, batch_limit=params.r_locator.label_batch_size,
  )

if __name__ == "__main__":
  main()
