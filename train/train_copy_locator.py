import argparse
import json
import math
import random
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import torch

from cache_copy_locator import DEFAULT_CACHE, cache_features, token_ids
from common import ROOT, save_checkpoint
from copy_locator import BLOCK_SIZE, VERSIONS, create_locator, get_loss_fn
from copy_locator.training import Anchors

def sample_anchors(row, rng, count, min_copy):
  prompt, cot, output = (
    row[k] for k in ("prompt_ids", "cot_ids", "output_ids")
  )
  tokens = token_ids(row)
  segments = [0] * len(prompt) + [1] * len(cot) + [2] * len(output)
  same, cross, early, covered, boundaries = [], [], [], set(), set()
  copies = (
    (len(prompt), row["copy_cot"]),
    (len(prompt) + len(cot), row["copy_output"]),
  )
  for offset, spans in copies:
    for i, left, right in spans:
      start, size = offset + i, right - left
      for delta in range(size - min_copy + 1):
        anchor = (start + delta, left + delta, right)
        within = anchor[1] // BLOCK_SIZE == (right - 1) // BLOCK_SIZE
        (same if within else cross).append(anchor)
        if delta < min_copy:
          early.append(anchor)
      covered.update(range(start, start + size))
      boundaries.add(start + size)

  hard, ordinary = [], []
  for t in range(max(len(prompt), min_copy), len(tokens)):
    if t not in covered:
      (hard if t in boundaries else ordinary).append((t, -1, -1))

  def take(pool, n):
    if not pool:
      return []
    return rng.sample(pool, min(n, len(pool))) + rng.choices(
      pool, k=max(0, n - len(pool)),
    )

  n_pos, n_hard = round(count * 0.45), round(count * 0.35)
  early_sample = rng.sample(early, min(len(early), n_pos // 4))
  n_rest = n_pos - len(early_sample)
  n_same = 0
  if same:
    n_same = min(n_rest, max(1, n_pos // 4)) if cross else n_rest
  anchors = early_sample + take(same, n_same) + take(cross, n_rest - n_same)
  anchors += take(hard, n_hard) + take(ordinary, count - n_pos - n_hard)
  anchors += take(same + cross + hard + ordinary, count - len(anchors))
  return tokens, segments[:-1], anchors

def load_hidden(path):
  hidden = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
  return tuple(h.reshape(-1, h.size(-1)) for h in hidden)

def load_x(locator, path, segments):
  device = locator.seg_emb.weight.device
  return locator.encode_step(
    [h.to(device, non_blocking=True) for h in load_hidden(path)],
    torch.tensor(segments, device=device),
  )

@torch.inference_mode()
def validate(locator, validation):
  rng = random.Random(17)
  totals = defaultdict(Counter)
  device = locator.seg_emb.weight.device
  for row, path in validation:
    tokens, segments, anchors = sample_anchors(row, rng, 32, locator.min_copy)
    if not anchors:
      continue
    counts = totals[row.get("domain", "data")]
    prompt = row["prompt_ids"]
    session = locator.new_session(prompt, len(tokens) - len(prompt))
    hidden = [h.to(device, non_blocking=True) for h in load_hidden(path)]
    for t, left, right in sorted(anchors):
      start = session.visible
      session.commit(
        tokens[start:t], [h[start:t] for h in hidden],
        segments=segments[start:t],
      )
      next_id = tokens[t]
      if left >= 0:
        counts["positive"] += 1
        length = right - left
        answer = tokens[t : t + length]
        counts["covered"] += any(
          p + length <= t and tokens[p : p + length] == answer
          for p in session.start_positions(next_id)
        )
      draft = session.propose(tokens[:t], None, next_id, t)
      if draft:
        counts["proposed"] += 1
        n = locator.min_copy
        counts["matched"] += draft[:n] == tokens[t : t + n]
    x = session.x[:session.visible]
    visible, left, right = Anchors(x, anchors).ends()
    if len(left):
      ends = locator.predict_end(x, visible, left, *session.end_features())
      counts["end_exact"] += (ends == right).sum().item()
      counts["end_long"] += (ends > right).sum().item()
  for domain, c in sorted(totals.items()):
    print(
      f"val {domain} recall={c['covered']}/{c['positive']} "
      f"prefix_match={c['matched']}/{c['proposed']} "
      f"oracle_l_end_exact={c['end_exact']}/{c['positive']} "
      f"end_long={c['end_long']}/{c['positive']}", flush=True,
    )

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--version", choices=VERSIONS, default="v2")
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
  parser.add_argument("--val-size", type=int, default=41)
  parser.add_argument("--grad-accum", type=int, default=8)
  parser.add_argument("--anchors", type=int, default=32)
  parser.add_argument("--lr", type=float, default=3e-4)
  args = parser.parse_args()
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
  paths = cache_features(rows + val_rows, args.model, args.cache)
  d_model = load_hidden(paths[0])[0].size(-1)
  locator = create_locator(args.version, d_model=d_model).cuda()
  loss_fn = get_loss_fn(args.version)
  train = list(zip(rows, paths))
  if args.validation_data is None:
    rng.shuffle(train)
    val_size = min(args.val_size, len(train) - 1)
    validation, train = train[:val_size], train[val_size:]
  else:
    validation = list(zip(val_rows, paths[len(rows):]))
  print(f"train={len(train)} validation={len(validation)}", flush=True)
  if args.init is not None:
    state = torch.load(args.init, map_location="cpu", weights_only=True)
    locator.load_state_dict(state)
    print(f"initialized from {args.init}", flush=True)
    validate(locator, validation)

  optimizer = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  steps = args.epochs * math.ceil(len(train) / args.grad_accum)
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
  output.parent.mkdir(parents=True, exist_ok=True)
  step = 0
  for epoch in range(args.epochs):
    rng.shuffle(train)
    for start in range(0, len(train), args.grad_accum):
      batch = [
        (
          len(row["prompt_ids"]), path,
          *sample_anchors(row, rng, args.anchors, locator.min_copy),
        )
        for row, path in train[start : start + args.grad_accum]
      ]
      n = sum(len(anchors) for *_, anchors in batch)
      if not n:
        continue
      n_pos = sum(left >= 0 for *_, anchors in batch for _, left, _ in anchors)
      totals = {}
      optimizer.zero_grad(set_to_none=True)
      for prompt_len, path, tokens, segments, anchors in batch:
        if not anchors:
          continue
        x = load_x(locator, path, segments)
        losses = loss_fn(locator, x, tokens, prompt_len, anchors)
        scaled = {
          key: value / (n if key in ("start", "start_block") else max(n_pos, 1))
          for key, value in losses.items()
        }
        sum(scaled.values()).backward()
        for key, value in scaled.items():
          totals[key] = totals.get(key, 0) + value.detach()
      torch.nn.utils.clip_grad_norm_(locator.parameters(), 1.0)
      optimizer.step()
      schedule.step()
      step += 1
      if step == 1 or step % 10 == 0 or step == steps:
        values = torch.stack(list(totals.values())).tolist()
        metrics = " ".join(f"{k}={v:.4f}" for k, v in zip(totals, values))
        print(f"step {step}/{steps} {metrics}", flush=True)
    print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
    validate(locator, validation)
    save_checkpoint(locator, output)

if __name__ == "__main__":
  main()
