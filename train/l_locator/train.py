from collections import Counter, defaultdict
import random

import torch

from evo_infer.l_locator import (
  COARSE_WINDOW, DEFAULT_L_BACKEND, L_BACKENDS, MIN_COPY, N_HEADS,
  RIGHT_WINDOW, TOP_M, StartIndex, build_l_locator,
)
from evo_infer.l_locator.training import candidate_batch_cpu
from ..locator_common import (
  LocatorDataset, backward_chunks, build_parser, gpu_autocast, load_hidden,
  load_query, load_x, prepare_splits, print_val_loss, row_turns, run_training,
  sample_anchors,
)
from ..utils import ROOT

def backward_l(
  locator, x, q, tokens, prompt_len, anchors, candidates, n, batch_size,
):
  def loss_fn(f, a, qc, sl):
    cands = tuple(t[sl] for t in candidates)
    return locator.loss(f, tokens, prompt_len, a, qc, cands)

  return backward_chunks(x, q, anchors, n, batch_size, loss_fn)

def LDataset(items, min_copy, anchors_per_row, seed):
  return LocatorDataset(
    items, min_copy, anchors_per_row, seed, with_candidates=True,
  )

@torch.no_grad()
def eval_l(locator, validation, anchors_per_row=32):
  locator.eval()
  rng = random.Random(17)
  totals = defaultdict(Counter)
  for row, source in validation:
    tokens, anchors = sample_anchors(
      row, rng, anchors_per_row, locator.min_copy,
    )
    if not anchors:
      continue
    counts = totals[row.get("domain", "data")]
    prompt = row_turns(row)[0]["prompt_ids"]
    last = max(t for t, _, _ in anchors)
    dev = locator.out_norm.weight.device
    hidden = load_hidden(source, tokens[:last])
    with gpu_autocast(dev):
      x = load_x(locator, hidden, last)
      q_all = load_query(locator, hidden, anchors)
      cache = locator.prepare_eval(x)
    del hidden
    counts["anchors"] += len(anchors)
    index = StartIndex(prompt, locator.min_copy)
    for idx, (t, left, right) in sorted(
      enumerate(anchors), key=lambda kv: kv[1][0],
    ):
      index.extend(tokens[index.visible:t])
      cands = index.candidates(tokens[t])
      if left >= 0:
        counts["positive"] += 1
        length = right - left
        ans = tokens[t : t + length]
        counts["covered"] += any(
          p + length <= t and tokens[p : p + length] == ans for p, _ in cands
        )
      else:
        counts["negative"] += 1
      q = None if q_all is None else q_all[idx : idx + 1]
      with gpu_autocast(dev):
        found = locator.locate(x[:t], cands, None, q, cache, None)
      if found is not None:
        counts["proposed"] += 1
        counts["false_positive"] += left < 0
        n = locator.min_copy
        counts["matched"] += tokens[found : found + n] == tokens[t : t + n]
    raw = candidate_batch_cpu(tokens, len(prompt), anchors, locator.min_copy)
    cands = tuple(t.to(dev, non_blocking=True) for t in raw)
    with gpu_autocast(dev):
      losses = locator.loss(x, tokens, len(prompt), anchors, q_all, cands)
    counts["loss"] += sum(v.item() for v in losses.values())
  return totals

def validate_l(locator, validation, anchors_per_row=32):
  totals = eval_l(locator, validation, anchors_per_row)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} recall={c['covered']}/{c['positive']} "
      f"prefix_match={c['matched']}/{c['proposed']}",
      flush=True,
    )
  return print_val_loss(totals)

def main():
  p = build_parser(ROOT / "checkpoints/l_locator.pt")
  p.add_argument(
    "--backend", default=DEFAULT_L_BACKEND, choices=sorted(L_BACKENDS),
  )
  args = p.parse_args()
  train, validation, d_model = prepare_splits(args)
  locator = build_l_locator(
    args.backend, d_model=d_model, d=512, min_copy=MIN_COPY,
    coarse_window=COARSE_WINDOW, right_window=RIGHT_WINDOW, top_m=TOP_M,
    n_heads=N_HEADS,
  ).cuda()
  dev = locator.out_norm.weight.device

  def step(item, x, q, n, bs):
    cands = tuple(t.to(dev, non_blocking=True) for t in item["candidates"])
    return backward_l(
      locator, x, q, item["tokens"], item["prompt_len"], item["anchors"],
      cands, n, bs,
    )

  run_training(
    locator, train, validation, args, step, validate_l, with_candidates=True,
  )

if __name__ == "__main__":
  main()
