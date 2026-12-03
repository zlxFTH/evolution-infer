import argparse
import json
import math
import random
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import islice, repeat
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from copy_locator import BLOCK_SIZE, VERSION_CHOICES
from copy_locator import create_locator, get_loss_fn
from copy_locator.cache import HiddenExtractor, cache_features
from copy_locator.training import Anchors, candidate_batch_cpu
from copy_locator.v0 import CopyLocator as DenseLocator
from infer.train_utils import ROOT, save_checkpoint

def row_turns(row):
  return row["turns"] if "turns" in row else [row]

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def sample_anchors(row, rng, count, min_copy):
  tokens, segments = [], []
  early, rest, seen = [], [], set()
  covered, boundaries = set(), set()
  for turn in row_turns(row):
    for seg, key in enumerate(("prompt", "cot", "output")):
      offset = len(tokens)
      ids = turn[f"{key}_ids"]
      tokens.extend(ids)
      segments.extend([seg] * len(ids))
      if not seg:
        continue
      # Only the target position is local; source offsets are already global.
      for i, left, right in turn.get(f"copy_{key}", ()):
        start, size = offset + i, right - left
        for delta in range(size - min_copy + 1):
          anchor = (start + delta, left + delta, right)
          if anchor not in seen:
            seen.add(anchor)
            (early if delta < min_copy else rest).append(anchor)
        covered.update(range(start, start + size))
        boundaries.add(start + size)

  hard, ordinary = [], []
  for t in range(min_copy, len(tokens)):
    if segments[t] and t not in covered:
      (hard if t in boundaries else ordinary).append((t, -1, -1))

  def take(pool, n):
    return rng.sample(pool, min(n, len(pool))) if pool and n > 0 else []

  n_pos = round(count * 0.45)
  n_early = round(count * 0.35)
  n_rest = n_pos - n_early
  n_hard = round(count * 0.35)
  n_ordinary = count - n_pos - n_hard
  anchors = (
    take(early, n_early) + take(rest, n_rest)
    + take(hard, n_hard) + take(ordinary, n_ordinary)
  )
  if len(anchors) < count:
    picked = set(anchors)
    remaining = [a for a in early + rest + hard + ordinary if a not in picked]
    anchors += take(remaining, count - len(anchors))
  return tokens, segments[:-1], anchors

def load_hidden(source, ids=None):
  """Resolve an extractor, a cache path, or already loaded features."""
  if callable(source):
    return source(ids)
  if isinstance(source, (tuple, list)):
    return source
  hidden = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
  return tuple(h.reshape(-1, h.size(-1)) for h in hidden)

def load_x(locator, source, segments, ids=None):
  device = locator.seg_emb.weight.device
  hidden = [
    h[:len(segments)].to(device, non_blocking=True)
    for h in load_hidden(source, ids)
  ]
  seg_ids = torch.as_tensor(segments, dtype=torch.long, device=device)
  return locator.encode_step(hidden, seg_ids)

def load_query(locator, source, segments, anchors, ids=None):
  if not hasattr(locator, "encode_query"):
    return None
  device = locator.seg_emb.weight.device
  idx = [t - 1 for t, _, _ in anchors]
  hidden = [
    h[idx].to(device, non_blocking=True) for h in load_hidden(source, ids)
  ]
  seg_ids = torch.as_tensor(segments, dtype=torch.long)[idx].to(device)
  return locator.encode_query(hidden, seg_ids)

def microbatch_size(tokens, anchors, dense, limit=None):
  if limit is not None:
    return min(limit, max(len(anchors), 1))
  return 8 if dense and len(tokens) > 4096 else max(len(anchors), 1)

def scale_losses(losses, n, n_pos):
  start_keys = ("start", "start_block", "coarse")
  return {
    key: value / (n if key in start_keys else max(n_pos, 1))
    for key, value in losses.items()
  }

def backward_row(
  locator, x, tokens, prompt_len, anchors, loss_fn, n, n_pos, batch_size,
  q=None, candidates=None,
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
    kwargs = {} if queries is None else {"q": queries[i : i + batch_size]}
    if candidates is not None:
      kwargs["candidates"] = tuple(t[i : i + batch_size] for t in candidates)
    losses = loss_fn(locator, features, tokens, prompt_len, chunk, **kwargs)
    scaled = scale_losses(losses, n, n_pos)
    sum(scaled.values()).backward()
    totals.update({key: value.detach() for key, value in scaled.items()})
  if split:
    if queries is not None and queries.grad is not None:
      torch.autograd.backward((x, q), (features.grad, queries.grad))
    else:
      x.backward(features.grad)
  return totals

def gpu_autocast(device):
  if device.type == "cuda":
    return torch.autocast("cuda", dtype=torch.bfloat16)
  return nullcontext()

class RowDataset(Dataset):
  def __init__(self, items, min_copy, anchors_per_row, version, seed):
    self.items = items
    self.min_copy = min_copy
    self.anchors_per_row = anchors_per_row
    self.version = version
    self.seed = seed

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, source = self.items[idx]
    rng = random.Random(self.seed + idx)
    tokens, segments, anchors = sample_anchors(
      row, rng, self.anchors_per_row, self.min_copy,
    )
    if not anchors:
      return None
    last = max(t for t, _, _ in anchors)
    segs = torch.tensor(segments[:last], dtype=torch.long)
    # Defer CUDA extraction until the row is used, not while batching.
    if not callable(source):
      source = tuple(h[:last].clone() for h in load_hidden(source))
    cands = None
    if self.version != "v1":
      cands = candidate_batch_cpu(
        tokens, prompt_length(row), anchors, self.min_copy,
        dense=self.version == "v0",
      )
    return {
      "prompt_len": prompt_length(row),
      "tokens": tokens,
      "segments": segs,
      "hidden_source": source,
      "anchors": anchors,
      "candidates": cands,
    }

@torch.no_grad()
def evaluation_counts(
  locator, validation, loss_fn=None, anchors_per_row=32, *,
  track_start_block=False,
):
  """Collect teacher-forced validation counts with fixed anchor sampling."""
  locator.eval()
  rng = random.Random(17)
  totals = defaultdict(Counter)
  for row, source in validation:
    tokens, segments, anchors = sample_anchors(
      row, rng, anchors_per_row, locator.min_copy,
    )
    if not anchors:
      continue
    counts = totals[row.get("domain", "data")]
    prompt = row_turns(row)[0]["prompt_ids"]
    last = max(t for t, _, _ in anchors)
    device = locator.seg_emb.weight.device
    hidden = load_hidden(source, tokens[:last])
    segments = segments[:last]
    with gpu_autocast(device):
      x = load_x(locator, hidden, segments)
      q_all = load_query(locator, hidden, segments, anchors)
    del hidden
    session = locator.new_session(prompt, last - len(prompt))
    for idx, (t, left, right) in sorted(
      enumerate(anchors), key=lambda kv: kv[1][0],
    ):
      start = session.visible
      session.commit_encoded(tokens[start:t], x[start:t])
      next_id = tokens[t]
      if left >= 0:
        counts["positive"] += 1
        length = right - left
        answer = tokens[t : t + length]
        counts["covered"] += any(
          p + length <= t and tokens[p : p + length] == answer
          for p in session.start_positions(next_id)
        )
      else:
        counts["negative"] += 1
      if q_all is not None:
        session.last_q = q_all[idx : idx + 1]
      draft = session.propose(tokens[:t], None, next_id, t)
      if draft:
        counts["proposed"] += 1
        counts["false_positive"] += left < 0
        n = locator.min_copy
        counts["matched"] += draft[:n] == tokens[t : t + n]
    batch_size = microbatch_size(
      tokens, anchors, isinstance(locator, DenseLocator),
      limit=getattr(locator, "anchor_batch_size", None),
    )
    end_features = session.end_features()
    n = len(anchors)
    n_pos = sum(left >= 0 for _, left, _ in anchors)
    with gpu_autocast(device):
      for i in range(0, n, batch_size):
        chunk = anchors[i : i + batch_size]
        q_chunk = None if q_all is None else q_all[i : i + batch_size]
        batch = Anchors(x, chunk)
        visible, left, right = batch.ends()
        if len(left):
          kwargs = {} if q_chunk is None else {"q": q_chunk[batch.positive]}
          ends = locator.predict_end(x, visible, left, *end_features, **kwargs)
          counts["end_exact"] += (ends == right).sum().item()
          counts["end_long"] += (ends > right).sum().item()
          if track_start_block:
            logits = locator.start_blocks(x, visible)
            blocks = logits.argmax(1) - 1  # Class 0 is NO_COPY.
            counts["block_hit"] += (blocks == left // BLOCK_SIZE).sum().item()
        if loss_fn is not None:
          kwargs = {} if q_chunk is None else {"q": q_chunk}
          losses = loss_fn(locator, x, tokens, len(prompt), chunk, **kwargs)
          scaled = scale_losses(losses, n, n_pos)
          counts["loss"] += sum(scaled.values()).item() * n
    counts["anchors"] += n
  return totals

def validate(locator, validation, loss_fn=None, anchors_per_row=32):
  totals = evaluation_counts(locator, validation, loss_fn, anchors_per_row)
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} recall={c['covered']}/{c['positive']} "
      f"prefix_match={c['matched']}/{c['proposed']} "
      f"oracle_l_end_exact={c['end_exact']}/{c['positive']} "
      f"end_long={c['end_long']}/{c['positive']}", flush=True,
    )
  if loss_fn is None:
    return 0.0
  n = sum(c["anchors"] for c in totals.values())
  val_loss = sum(c["loss"] for c in totals.values()) / n if n else math.inf
  print(f"val_loss={val_loss:.6f}", flush=True)
  return val_loss

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--version", choices=VERSION_CHOICES, default="v2")
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  parser.add_argument("--validation-data", type=Path)
  parser.add_argument("--init", type=Path)
  parser.add_argument("--output", type=Path)
  parser.add_argument(
    "--cache", type=Path, default=None, help="Opt into disk-cached features.",
  )
  parser.add_argument("--limit", type=int)
  parser.add_argument("--epochs", type=int, default=12)
  parser.add_argument("--patience", type=int, default=3)
  parser.add_argument("--val-size", type=int, default=41)
  parser.add_argument("--grad-accum", type=int, default=8)
  parser.add_argument("--anchors", type=int, default=1000)
  parser.add_argument(
    "--workers", type=int, default=12, help="Workers for disk-cached features.",
  )
  parser.add_argument("--lr", type=float, default=3e-4)
  args = parser.parse_args()
  if args.patience < 1:
    parser.error("--patience must be positive")
  output = args.output or ROOT / f"checkpoints/copy_locator_{args.version}.pt"

  with args.data.open(encoding="utf-8") as stream:
    rows = list(islice(map(json.loads, stream), args.limit))
  val_rows = []
  if args.validation_data is not None:
    with args.validation_data.open(encoding="utf-8") as stream:
      val_rows = list(map(json.loads, stream))
  print(f"version={args.version} rows={len(rows)}", flush=True)
  torch.manual_seed(42)
  rng = random.Random(42)
  if args.validation_data is None:
    rng.shuffle(rows)
    val_size = min(max(args.val_size, 0), len(rows) - 1)
    val_rows, rows = rows[:val_size], rows[val_size:]
  if not rows:
    parser.error("training set must be nonempty")
  if args.cache is None:
    extractor = HiddenExtractor(args.model)
    sources = repeat(extractor)
    d_model = extractor.d_model
  else:
    paths = cache_features(rows + val_rows, args.model, args.cache)
    sources = iter(paths)
    d_model = load_hidden(paths[0])[0].size(-1)
  train = list(zip(rows, sources))
  validation = list(zip(val_rows, sources))
  locator = create_locator(args.version, d_model=d_model).cuda()
  loss_fn = get_loss_fn(args.version)
  print(f"train={len(train)} validation={len(validation)}", flush=True)
  if args.init is not None:
    state = torch.load(args.init, map_location="cpu", weights_only=True)
    locator.load_state_dict(state)
    print(f"initialized from {args.init}", flush=True)
    validate(locator, validation, loss_fn, args.anchors)

  optimizer = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  steps = args.epochs * math.ceil(len(train) / args.grad_accum)
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
  output.parent.mkdir(parents=True, exist_ok=True)
  step = stale_epochs = 0
  best_val_loss = math.inf
  device = locator.seg_emb.weight.device
  workers = args.workers if args.cache is not None else 0

  def flush_step(batch):
    nonlocal step
    items = [item for item in batch if item is not None]
    n = sum(len(item["anchors"]) for item in items)
    if not n:
      return
    n_pos = sum(
      left >= 0 for item in items for _, left, _ in item["anchors"]
    )
    totals = Counter()
    optimizer.zero_grad(set_to_none=True)
    for item in items:
      tokens, anchors = item["tokens"], item["anchors"]
      batch_size = microbatch_size(
        tokens, anchors, args.version == "v0",
        limit=getattr(locator, "anchor_batch_size", None),
      )
      segments = item["segments"]
      hidden = load_hidden(item["hidden_source"], tokens[:len(segments)])
      with gpu_autocast(device):
        x = load_x(locator, hidden, segments)
        q = load_query(locator, hidden, segments, anchors)
        del hidden
        cands = item["candidates"]
        if cands is not None:
          cands = tuple(t.to(device, non_blocking=True) for t in cands)
        totals.update(backward_row(
          locator, x, tokens, item["prompt_len"], anchors, loss_fn, n,
          n_pos, batch_size, q=q, candidates=cands,
        ))
    torch.nn.utils.clip_grad_norm_(locator.parameters(), 1.0)
    optimizer.step()
    schedule.step()
    step += 1
    if step == 1 or step % 10 == 0 or step == steps:
      values = torch.stack(list(totals.values())).tolist()
      metrics = " ".join(f"{k}={v:.4f}" for k, v in zip(totals, values))
      print(f"step {step}/{steps} {metrics}", flush=True)

  for epoch in range(args.epochs):
    locator.train()
    dataset = RowDataset(
      train, locator.min_copy, args.anchors, args.version,
      42 + epoch * 100000,
    )
    loader = DataLoader(
      dataset, batch_size=None, shuffle=True, num_workers=workers,
      pin_memory=device.type == "cuda",
      prefetch_factor=2 if workers else None,
    )
    buf = []
    for item in loader:
      buf.append(item)
      if len(buf) == args.grad_accum:
        flush_step(buf)
        buf.clear()
    if buf:
      flush_step(buf)
    print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
    if validation:
      val_loss = validate(locator, validation, loss_fn, args.anchors)
      if val_loss < best_val_loss:
        best_val_loss, stale_epochs = val_loss, 0
        save_checkpoint(locator, output)
      else:
        stale_epochs += 1
        if stale_epochs >= args.patience:
          print(f"early stop: best val_loss={best_val_loss:.6f}", flush=True)
          break
    else:
      save_checkpoint(locator, output)

if __name__ == "__main__":
  main()
