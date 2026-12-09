import argparse
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from evo_infer.copygen import CopyGenHeads, MIN_COPY, MIN_MATCH, SuffixMatcher
from evo_infer.copygen.heads import DEFAULT_DROPOUT
from evo_infer.copygen.matcher import MAX_CANDIDATES
from .utils.common import (
  ROOT, SEED, load_backbone, load_jsonl, prefill_hidden, save_checkpoint,
)

def training_example(row):
  turns = row["turns"] if "turns" in row else [row]
  if not turns:
    return None
  prompt = turns[0]["prompt_ids"]
  matcher = SuffixMatcher(prompt, 0)
  matched, lengths, gen_mask = [], [], []
  for j, turn in enumerate(turns):
    if j:
      for tok in turn["prompt_ids"]:
        matcher.append(tok, 0)
      n = len(turn["prompt_ids"])
      matched.extend([0] * n)
      lengths.extend([0] * n)
      gen_mask.extend([False] * n)
    for seg, key in ((1, "cot_ids"), (2, "output_ids")):
      target = turn[key]
      for i, tok in enumerate(target):
        matched.append(matcher.longest)
        best = 0
        for s in matcher.candidates(MAX_CANDIDATES):
          limit = min(matcher.seg_ends[matcher.segs[s]] - s, len(target) - i)
          k = 0
          while k < limit and matcher.tokens[s + k] == target[i + k]:
            k += 1
          best = max(best, k)
        lengths.append(best)
        gen_mask.append(True)
        matcher.append(tok, seg)
  if not any(gen_mask[max(1 - len(prompt), 0):]):
    return None
  return matcher.tokens[:-1], len(prompt), matched, lengths, gen_mask

def train_loss(backbone, heads, example, device="cuda"):
  ids, p_len, matched, lengths, gen_mask = example
  tokens = torch.tensor(ids, dtype=torch.long, device=device)
  with torch.no_grad():
    hidden, _ = prefill_hidden(backbone, tokens)
  start, skip = max(p_len - 1, 0), max(1 - p_len, 0)
  n = max(0, min(len(ids) - start, len(hidden) - start, len(gen_mask) - skip))
  sl = slice(skip, skip + n)
  mask = torch.tensor(gen_mask[sl], device=device, dtype=torch.bool)
  m = torch.tensor(matched[sl], device=device, dtype=torch.long)[mask]
  l = torch.tensor(lengths[sl], device=device, dtype=torch.long)[mask]
  feat = heads.features(hidden[start : start + n][mask], m)
  copy = (m >= MIN_MATCH) & (l >= MIN_COPY)
  logits = heads.trigger_head(feat).float()
  trig = F.cross_entropy(logits, copy.long()) if len(m) else logits.sum()
  len_loss = F.smooth_l1_loss(
    heads.log_length(feat[copy]).squeeze(-1), l[copy].float().log(), beta=1.0,
  ) if copy.any() else trig.new_zeros(())
  return trig, len_loss

def load_examples(path, limit=None):
  return [
    ex for row in load_jsonl(path, limit)
    if (ex := training_example(row)) is not None
  ]

@torch.inference_mode()
def validate(backbone, heads, examples, len_weight, device="cuda"):
  heads.eval()
  total = sum(
    (t + len_weight * l).item()
    for t, l in (train_loss(backbone, heads, ex, device) for ex in examples)
  )
  val_loss = total / len(examples)
  print(f"val_loss={val_loss:.6f}", flush=True)
  return val_loss

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/copygen_code.pt",
  )
  p.add_argument("--validation-data", type=Path)
  p.add_argument("--limit", type=int)
  p.add_argument("--epochs", type=int, default=1)
  p.add_argument("--patience", type=int, default=3)
  p.add_argument("--grad-accum", type=int, default=16)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--len-weight", type=float, default=1.0)
  args = p.parse_args()
  assert args.patience > 0, "--patience must be positive"

  examples = load_examples(args.data, args.limit)
  assert examples, "no training examples found"
  val = load_examples(args.validation_data) if args.validation_data else None
  assert val is None or val, "no validation examples found"

  torch.manual_seed(SEED)
  rng = random.Random(SEED)
  backbone = load_backbone(args.model)
  heads = CopyGenHeads(
    backbone.params.model.hidden_size, DEFAULT_DROPOUT,
  ).to("cuda").train()
  params = list(heads.parameters())
  opt = torch.optim.AdamW(params, lr=args.lr)
  steps = args.epochs * math.ceil(len(examples) / args.grad_accum)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  step, stale, best = 0, 0, math.inf
  for epoch in range(args.epochs):
    heads.train()
    rng.shuffle(examples)
    for i in range(0, len(examples), args.grad_accum):
      batch = examples[i : i + args.grad_accum]
      opt.zero_grad(set_to_none=True)
      losses = torch.zeros(2, device="cuda")
      for ex in batch:
        trig, length = train_loss(backbone, heads, ex)
        ((trig + args.len_weight * length) / len(batch)).backward()
        losses += torch.stack((trig.detach(), length.detach()))
      torch.nn.utils.clip_grad_norm_(params, 1.0)
      opt.step()
      sched.step()
      step += 1
      t, l = (losses / len(batch)).tolist()
      print(f"step {step}/{steps} trigger={t:.4f} length={l:.4f}", flush=True)
      if val is None and (step == 1 or step % 10 == 0 or step == steps):
        save_checkpoint(heads, args.output)
    if val is None:
      continue
    print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
    val_loss = validate(backbone, heads, val, args.len_weight)
    if val_loss < best:
      best, stale = val_loss, 0
      save_checkpoint(heads, args.output)
    else:
      stale += 1
      if stale >= args.patience:
        print(f"early stop: best val_loss={best:.6f}", flush=True)
        break

if __name__ == "__main__":
  main()
