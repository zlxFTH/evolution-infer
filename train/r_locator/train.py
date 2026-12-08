import math
import random
from collections import Counter, defaultdict

import torch
from torch.utils.data import Dataset

from evo_infer.r_locator import (
  DEFAULT_MAX_SCAN, DEFAULT_R_BACKEND, DEFAULT_WINDOW, EARLY_STOP_EPS,
  MAX_TRAIN_LEN, MIN_COPY, N_HEADS, R_BACKENDS, SCAN_CHUNK, TRAIN_WINDOWS,
  build_r_locator,
)
from evo_infer.r_locator.encoder import Anchors
from ..locator_common import (
  build_parser, gpu_autocast, load_hidden, load_query, load_x,
  microbatch_size, positive_anchors, prepare_splits, prompt_length,
  run_training, sample_anchors,
)
from ..utils import ROOT

def backward_r(locator, x, anchors, n_pos, batch_size, q=None):
  totals = Counter()
  if not anchors:
    return totals
  # Accumulate gradients at x and q, then backprop through encoders once.
  split = len(anchors) > batch_size
  features = x.detach().requires_grad_() if split else x
  queries = q
  if split and q is not None:
    queries = q.detach().requires_grad_(q.requires_grad)
  for i in range(0, len(anchors), batch_size):
    chunk = anchors[i : i + batch_size]
    q_chunk = None if queries is None else queries[i : i + batch_size]
    losses = locator.loss(features, chunk, q_chunk)
    scaled = {
      key: value / max(n_pos, 1) for key, value in losses.items()
    }
    total = sum(scaled.values())
    # Fully masked microbatches produce detached zeros.
    if not total.requires_grad:
      continue
    total.backward()
    totals.update({key: value.detach() for key, value in scaled.items()})
  if split and features.grad is not None:
    if queries is not None and queries.grad is not None:
      torch.autograd.backward((x, q), (features.grad, queries.grad))
    else:
      x.backward(features.grad)
  return totals

class RDataset(Dataset):
  def __init__(self, items, min_copy, anchors_per_row, seed):
    self.items = items
    self.min_copy = min_copy
    self.anchors_per_row = anchors_per_row
    self.seed = seed

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, source = self.items[idx]
    rng = random.Random(self.seed + idx)
    tokens, anchors = sample_anchors(
      row, rng, self.anchors_per_row, self.min_copy,
    )
    anchors = positive_anchors(anchors)
    if not anchors:
      return None
    last = max(t for t, _, _ in anchors)
    # Defer CUDA extraction until the row is used, not while batching.
    if not callable(source):
      source = tuple(h[:last].clone() for h in load_hidden(source))
    return {
      "prompt_len": prompt_length(row),
      "tokens": tokens,
      "length": last,
      "hidden_source": source,
      "anchors": anchors,
      "candidates": None,
    }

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
    device = locator.out_norm.weight.device
    hidden = load_hidden(source, tokens[:last])
    with gpu_autocast(device):
      x = load_x(locator, hidden, last)
      q_all = load_query(locator, hidden, positives)
      cache = locator.prepare_eval(x)
    del hidden
    counts["anchors"] += len(positives)
    counts["positive"] += len(positives)
    with gpu_autocast(device):
      for i in range(0, len(positives), 8):
        chunk = positives[i : i + 8]
        visible, left, right = Anchors(x, chunk).ends()
        q = None if q_all is None else q_all[i : i + 8]
        if hasattr(locator, "window"):
          ends = locator.predict_end(x, visible, left, cache, q, None)
        elif hasattr(locator, "max_scan"):
          ends = locator.predict_end(x, visible, left, cache, q, None)
        else:
          ends = locator.predict_end(x, visible, left, cache, q)
        counts["end_exact"] += (ends == right).sum().item()
        counts["end_long"] += (ends > right).sum().item()
      losses = locator.loss(x, positives, q_all)
    counts["loss"] += sum(value.item() for value in losses.values())
  return totals

def validate_r(locator, validation, anchors_per_row=32):
  totals = eval_r(locator, validation, anchors_per_row)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} end_exact={c['end_exact']}/{c['positive']} "
      f"end_long={c['end_long']}/{c['positive']}",
      flush=True,
    )
  n = sum(c["anchors"] for c in totals.values())
  val_loss = sum(c["loss"] for c in totals.values()) / n if n else math.inf
  print(f"val_loss={val_loss:.6f}", flush=True)
  return val_loss

def main():
  parser = build_parser(ROOT / "checkpoints/r_locator.pt")
  parser.add_argument(
    "--backend", default=DEFAULT_R_BACKEND, choices=sorted(R_BACKENDS),
  )
  args = parser.parse_args()
  train, validation, d_model = prepare_splits(args)
  if args.backend == "two_stage":
    locator = build_r_locator(
      args.backend, d_model=d_model, d=512, d_span=None, min_copy=MIN_COPY,
    ).cuda()
  elif args.backend == "full_attn":
    locator = build_r_locator(
      args.backend, d_model=d_model, d=512, min_copy=MIN_COPY,
      window=DEFAULT_WINDOW, train_windows=TRAIN_WINDOWS, n_heads=N_HEADS,
    ).cuda()
  else:
    locator = build_r_locator(
      args.backend, d_model=d_model, d=512, min_copy=MIN_COPY,
      max_scan=DEFAULT_MAX_SCAN, max_train_len=MAX_TRAIN_LEN,
      scan_chunk=SCAN_CHUNK, early_stop_eps=EARLY_STOP_EPS, n_heads=N_HEADS,
    ).cuda()

  def make_dataset(epoch):
    seed = 42 + epoch * 100000
    return RDataset(train, locator.min_copy, args.anchors, seed)

  def make_flush(locator, args, optimizer, schedule, steps):
    step = 0
    device = locator.out_norm.weight.device
    limit = getattr(locator, "anchor_batch_size", None)

    def flush(batch):
      nonlocal step
      items = [item for item in batch if item is not None]
      n = sum(len(item["anchors"]) for item in items)
      if not n:
        return
      totals = Counter()
      optimizer.zero_grad(set_to_none=True)
      for item in items:
        tokens, anchors = item["tokens"], item["anchors"]
        length = item["length"]
        hidden = load_hidden(item["hidden_source"], tokens[:length])
        with gpu_autocast(device):
          x = load_x(locator, hidden, length)
          q = load_query(locator, hidden, anchors)
          del hidden
          totals.update(backward_r(
            locator, x, anchors, n, microbatch_size(anchors, limit), q=q,
          ))
      torch.nn.utils.clip_grad_norm_(locator.parameters(), 1.0)
      optimizer.step()
      schedule.step()
      step += 1
      if step == 1 or step % 10 == 0 or step == steps:
        values = torch.stack(list(totals.values())).tolist()
        metrics = " ".join(f"{k}={v:.4f}" for k, v in zip(totals, values))
        print(f"step {step}/{steps} {metrics}", flush=True)

    return flush

  run_training(
    locator, train, validation, args, args.output, make_dataset, make_flush,
    validate_r,
  )

if __name__ == "__main__":
  main()
