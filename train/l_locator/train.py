import math
import random
from collections import Counter, defaultdict

import torch
from torch.utils.data import Dataset

from evo_infer.l_locator import (
  COARSE_WINDOW, DEFAULT_L_BACKEND, L_BACKENDS, MIN_COPY, N_HEADS,
  RIGHT_WINDOW, TOP_M, StartIndex, build_l_locator,
)
from evo_infer.l_locator.training import candidate_batch_cpu
from ..locator_common import (
  build_parser, gpu_autocast, load_hidden, load_query, load_x,
  microbatch_size, prepare_splits, prompt_length, row_turns,
  run_training, sample_anchors,
)
from ..utils import ROOT

def backward_l(
  locator, x, q, tokens, prompt_len, anchors, candidates, n, batch_size,
):
  # Accumulate gradients at x and q, then backprop through the encoders once.
  split = len(anchors) > batch_size
  features = x.detach().requires_grad_() if split else x
  queries = q
  if split and q is not None:
    queries = q.detach().requires_grad_(q.requires_grad)
  totals = Counter()
  for i in range(0, len(anchors), batch_size):
    chunk = anchors[i : i + batch_size]
    q_chunk = None if queries is None else queries[i : i + batch_size]
    c_chunk = tuple(t[i : i + batch_size] for t in candidates)
    losses = locator.loss(
      features, tokens, prompt_len, chunk, q_chunk, c_chunk,
    )
    scaled = {key: value / n for key, value in losses.items()}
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

class LDataset(Dataset):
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
    if not anchors:
      return None
    last = max(t for t, _, _ in anchors)
    # Defer CUDA extraction until the row is used, not while batching.
    if not callable(source):
      source = tuple(h[:last].clone() for h in load_hidden(source))
    prompt_len = prompt_length(row)
    cands = candidate_batch_cpu(tokens, prompt_len, anchors, self.min_copy)
    return {
      "prompt_len": prompt_len,
      "tokens": tokens,
      "length": last,
      "hidden_source": source,
      "anchors": anchors,
      "candidates": cands,
    }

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
    device = locator.out_norm.weight.device
    hidden = load_hidden(source, tokens[:last])
    with gpu_autocast(device):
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
      candidates = index.candidates(tokens[t])
      if left >= 0:
        counts["positive"] += 1
        length = right - left
        answer = tokens[t : t + length]
        counts["covered"] += any(
          p + length <= t and tokens[p : p + length] == answer
          for p, _ in candidates
        )
      else:
        counts["negative"] += 1
      q = None if q_all is None else q_all[idx : idx + 1]
      with gpu_autocast(device):
        found = locator.locate(x[:t], candidates, None, q, cache, None)
      if found is not None:
        counts["proposed"] += 1
        counts["false_positive"] += left < 0
        n = locator.min_copy
        counts["matched"] += tokens[found : found + n] == tokens[t : t + n]
    cands = candidate_batch_cpu(
      tokens, len(prompt), anchors, locator.min_copy,
    )
    cands = tuple(t.to(device, non_blocking=True) for t in cands)
    with gpu_autocast(device):
      losses = locator.loss(
        x, tokens, len(prompt), anchors, q_all, cands,
      )
    counts["loss"] += sum(value.item() for value in losses.values())
  return totals

def validate_l(locator, validation, anchors_per_row=32):
  totals = eval_l(locator, validation, anchors_per_row)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} recall={c['covered']}/{c['positive']} "
      f"prefix_match={c['matched']}/{c['proposed']}",
      flush=True,
    )
  n = sum(c["anchors"] for c in totals.values())
  val_loss = sum(c["loss"] for c in totals.values()) / n if n else math.inf
  print(f"val_loss={val_loss:.6f}", flush=True)
  return val_loss

def main():
  parser = build_parser(ROOT / "checkpoints/l_locator.pt")
  parser.add_argument(
    "--backend", default=DEFAULT_L_BACKEND, choices=sorted(L_BACKENDS),
  )
  args = parser.parse_args()
  train, validation, d_model = prepare_splits(args)
  locator = build_l_locator(
    args.backend, d_model=d_model, d=512, min_copy=MIN_COPY,
    coarse_window=COARSE_WINDOW, right_window=RIGHT_WINDOW, top_m=TOP_M,
    n_heads=N_HEADS,
  ).cuda()

  def make_dataset(epoch):
    seed = 42 + epoch * 100000
    return LDataset(train, locator.min_copy, args.anchors, seed)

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
          cands = tuple(
            t.to(device, non_blocking=True) for t in item["candidates"]
          )
          totals.update(backward_l(
            locator, x, q, tokens, item["prompt_len"], anchors, cands, n,
            microbatch_size(anchors, limit),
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
    validate_l,
  )

if __name__ == "__main__":
  main()
