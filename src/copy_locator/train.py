import argparse
import json
import math
import random
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import torch

from copy_locator import BLOCK_SIZE, VERSION_CHOICES
from copy_locator import create_locator, get_loss_fn
from copy_locator.cache import DEFAULT_CACHE, cache_features
from copy_locator.training import Anchors
from copy_locator.v0 import CopyLocator as DenseLocator
from infer.train_utils import ROOT, save_checkpoint

def row_turns(row):
  return row["turns"] if "turns" in row else [row]

def prompt_length(row):
  return len(row_turns(row)[0]["prompt_ids"])

def sample_anchors(row, rng, count, min_copy):
  tokens, segments = [], []
  early, rest, covered, boundaries = [], [], set(), set()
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
          (early if delta < min_copy else rest).append(anchor)
        covered.update(range(start, start + size))
        boundaries.add(start + size)

  hard, ordinary = [], []
  for t in range(min_copy, len(tokens)):
    if segments[t] and t not in covered:
      (hard if t in boundaries else ordinary).append((t, -1, -1))

  def take(pool, n):
    if not pool:
      return []
    return rng.sample(pool, min(n, len(pool))) + rng.choices(
      pool, k=max(0, n - len(pool)),
    )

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
    anchors += take(early + rest + hard + ordinary, count - len(anchors))
  return tokens, segments[:-1], anchors

def load_hidden(path):
  hidden = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
  return tuple(h.reshape(-1, h.size(-1)) for h in hidden)

def load_x(locator, path, segments):
  device = locator.seg_emb.weight.device
  hidden = [
    h[:len(segments)].to(device, non_blocking=True) for h in load_hidden(path)
  ]
  return locator.encode_step(hidden, torch.tensor(segments, device=device))

def microbatch_size(tokens, anchors, dense):
  return 8 if dense and len(tokens) > 4096 else max(len(anchors), 1)

def scale_losses(losses, n, n_pos):
  return {
    key: value / (n if key in ("start", "start_block") else max(n_pos, 1))
    for key, value in losses.items()
  }

def backward_row(
  locator, x, tokens, prompt_len, anchors, loss_fn, n, n_pos, batch_size,
):
  # Accumulate the microbatch gradients at x, then backprop the encoder once.
  split = len(anchors) > batch_size
  features = x.detach().requires_grad_() if split else x
  totals = Counter()
  for i in range(0, len(anchors), batch_size):
    chunk = anchors[i : i + batch_size]
    losses = loss_fn(locator, features, tokens, prompt_len, chunk)
    scaled = scale_losses(losses, n, n_pos)
    sum(scaled.values()).backward()
    totals.update({key: value.detach() for key, value in scaled.items()})
  if split:
    x.backward(features.grad)
  return totals

@torch.inference_mode()
def evaluation_counts(
  locator, validation, loss_fn=None, anchors_per_row=32, *,
  track_start_block=False,
):
  """Collect teacher-forced validation counts with fixed anchor sampling."""
  locator.eval()
  rng = random.Random(17)
  totals = defaultdict(Counter)
  for row, path in validation:
    tokens, segments, anchors = sample_anchors(
      row, rng, anchors_per_row, locator.min_copy,
    )
    if not anchors:
      continue
    counts = totals[row.get("domain", "data")]
    prompt = row_turns(row)[0]["prompt_ids"]
    last = max(t for t, _, _ in anchors)
    x = load_x(locator, path, segments[:last])
    session = locator.new_session(prompt, last - len(prompt))
    for t, left, right in sorted(anchors):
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
      draft = session.propose(tokens[:t], None, next_id, t)
      if draft:
        counts["proposed"] += 1
        counts["false_positive"] += left < 0
        n = locator.min_copy
        counts["matched"] += draft[:n] == tokens[t : t + n]
    batch_size = microbatch_size(
      tokens, anchors, isinstance(locator, DenseLocator),
    )
    end_features = session.end_features()
    n = len(anchors)
    n_pos = sum(left >= 0 for _, left, _ in anchors)
    for i in range(0, n, batch_size):
      chunk = anchors[i : i + batch_size]
      visible, left, right = Anchors(x, chunk).ends()
      if len(left):
        ends = locator.predict_end(x, visible, left, *end_features)
        counts["end_exact"] += (ends == right).sum().item()
        counts["end_long"] += (ends > right).sum().item()
        if track_start_block:
          logits = locator.start_blocks(x, visible)
          blocks = logits.argmax(1) - 1  # Class 0 is NO_COPY.
          counts["block_hit"] += (blocks == left // BLOCK_SIZE).sum().item()
      if loss_fn is not None:
        losses = loss_fn(locator, x, tokens, len(prompt), chunk)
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
  parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
  parser.add_argument("--limit", type=int)
  parser.add_argument("--epochs", type=int, default=12)
  parser.add_argument("--patience", type=int, default=3)
  parser.add_argument("--val-size", type=int, default=41)
  parser.add_argument("--grad-accum", type=int, default=8)
  parser.add_argument("--anchors", type=int, default=32)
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
    val_size = min(args.val_size, len(rows) - 1)
    val_rows, rows = rows[:val_size], rows[val_size:]
  if not rows or not val_rows:
    parser.error("training and validation sets must both be nonempty")
  paths = cache_features(rows + val_rows, args.model, args.cache)
  d_model = load_hidden(paths[0])[0].size(-1)
  locator = create_locator(args.version, d_model=d_model).cuda()
  loss_fn = get_loss_fn(args.version)
  train = list(zip(rows, paths))
  validation = list(zip(val_rows, paths[len(rows):]))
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
  for epoch in range(args.epochs):
    locator.train()
    rng.shuffle(train)
    for start in range(0, len(train), args.grad_accum):
      batch = [
        (
          prompt_length(row), path,
          *sample_anchors(row, rng, args.anchors, locator.min_copy),
        )
        for row, path in train[start : start + args.grad_accum]
      ]
      n = sum(len(anchors) for *_, anchors in batch)
      if not n:
        continue
      n_pos = sum(left >= 0 for *_, anchors in batch for _, left, _ in anchors)
      totals = Counter()
      optimizer.zero_grad(set_to_none=True)
      for prompt_len, path, tokens, segments, anchors in batch:
        if not anchors:
          continue
        batch_size = microbatch_size(tokens, anchors, args.version == "v0")
        totals.update(backward_row(
          locator, load_x(locator, path, segments), tokens, prompt_len, anchors,
          loss_fn, n, n_pos, batch_size,
        ))
      torch.nn.utils.clip_grad_norm_(locator.parameters(), 1.0)
      optimizer.step()
      schedule.step()
      step += 1
      if step == 1 or step % 10 == 0 or step == steps:
        values = torch.stack(list(totals.values())).tolist()
        metrics = " ".join(f"{k}={v:.4f}" for k, v in zip(totals, values))
        print(f"step {step}/{steps} {metrics}", flush=True)
    print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
    val_loss = validate(locator, validation, loss_fn, args.anchors)
    if val_loss < best_val_loss:
      best_val_loss, stale_epochs = val_loss, 0
      save_checkpoint(locator, output)
    else:
      stale_epochs += 1
      if stale_epochs >= args.patience:
        print(f"early stop: best val_loss={best_val_loss:.6f}", flush=True)
        break

if __name__ == "__main__":
  main()
