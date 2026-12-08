import argparse
import json
import math
import random
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from evo_infer.copygen import CopyGenHeads, MIN_COPY, MIN_MATCH, SuffixMatcher
from evo_infer.copygen.heads import DEFAULT_DROPOUT
from evo_infer.copygen.matcher import MAX_CANDIDATES
from .utils import ROOT, load_backbone, save_checkpoint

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
        matched.append(0)
        lengths.append(0)
        gen_mask.append(False)
    for seg, key in ((1, "cot_ids"), (2, "output_ids")):
      target = turn[key]
      for i, tok in enumerate(target):
        matched.append(matcher.longest)
        best_len = 0
        for s in matcher.candidates(MAX_CANDIDATES):
          src_end = matcher.seg_ends[matcher.segs[s]]
          limit = min(src_end - s, len(target) - i)
          length = 0
          while length < limit:
            if matcher.tokens[s + length] != target[i + length]:
              break
            length += 1
          best_len = max(best_len, length)
        lengths.append(best_len)
        gen_mask.append(True)
        matcher.append(tok, seg)
  if not any(gen_mask[max(1 - len(prompt), 0):]):
    return None
  return matcher.tokens[:-1], len(prompt), matched, lengths, gen_mask

def train_loss(backbone, heads, example, device="cuda"):
  ids, p_len, matched, lengths, gen_mask = example
  tokens = torch.tensor(ids, dtype=torch.long, device=device)
  positions = torch.arange(tokens.numel(), device=device)
  with torch.no_grad():
    hidden, _ = backbone.model(positions, tokens, None, (), None)

  # The hidden state at t - 1 predicts the token at t.
  start, skip = max(p_len - 1, 0), max(1 - p_len, 0)
  n = max(0, min(len(ids) - start, len(hidden) - start, len(gen_mask) - skip))
  labels = slice(skip, skip + n)
  mask = torch.tensor(gen_mask[labels], device=device, dtype=torch.bool)
  m = torch.tensor(matched[labels], device=device, dtype=torch.long)[mask]
  l = torch.tensor(lengths[labels], device=device, dtype=torch.long)[mask]
  feat = heads.features(hidden[start : start + n][mask], m)
  copy = (m >= MIN_MATCH) & (l >= MIN_COPY)
  logits = heads.trigger_head(feat).float()
  trig_loss = F.cross_entropy(logits, copy.long()) if len(m) else logits.sum()
  len_loss = F.smooth_l1_loss(
    heads.log_length(feat[copy]).squeeze(-1), l[copy].float().log(), beta=1.0,
  ) if copy.any() else trig_loss.new_zeros(())
  return trig_loss, len_loss

def load_examples(path, limit=None):
  with path.open(encoding="utf-8") as stream:
    return [
      example for row in islice(map(json.loads, stream), limit)
      if (example := training_example(row)) is not None
    ]

@torch.inference_mode()
def validate(backbone, heads, examples, len_weight, device="cuda"):
  heads.eval()
  total = 0.0
  for example in examples:
    trig, length = train_loss(backbone, heads, example, device)
    total += (trig + len_weight * length).item()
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

  if args.patience < 1:
    p.error("--patience must be positive")
  examples = load_examples(args.data, args.limit)
  if not examples:
    p.error("no training examples found")
  validation = None
  if args.validation_data is not None:
    validation = load_examples(args.validation_data)
    if not validation:
      p.error("no validation examples found")
  pos = total = 0
  for _, p_len, matched, lengths, gen_mask in examples:
    skip = max(1 - p_len, 0)
    for m, length, gen in zip(matched[skip:], lengths[skip:], gen_mask[skip:]):
      if gen:
        total += 1
        pos += m >= MIN_MATCH and length >= MIN_COPY
  print(f"rows={len(examples)} copy={pos} gen={total - pos}", flush=True)

  torch.manual_seed(42)
  rng = random.Random(42)
  backbone = load_backbone(args.model)
  heads = CopyGenHeads(
    backbone.params.model.hidden_size, DEFAULT_DROPOUT,
  ).to("cuda").train()
  params = list(heads.parameters())
  opt = torch.optim.AdamW(params, lr=args.lr)
  steps = args.epochs * math.ceil(len(examples) / args.grad_accum)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  step = stale_epochs = 0
  best_val_loss = math.inf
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
      trig, length = (losses / len(batch)).tolist()
      print(
        f"step {step}/{steps} trigger={trig:.4f} length={length:.4f}",
        flush=True,
      )
      if validation is None and (step == 1 or step % 10 == 0 or step == steps):
        save_checkpoint(heads, args.output)
    if validation is not None:
      print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
      val_loss = validate(backbone, heads, validation, args.len_weight)
      if val_loss < best_val_loss:
        best_val_loss, stale_epochs = val_loss, 0
        save_checkpoint(heads, args.output)
      else:
        stale_epochs += 1
        if stale_epochs >= args.patience:
          print(f"early stop: best val_loss={best_val_loss:.6f}", flush=True)
          break

if __name__ == "__main__":
  main()
