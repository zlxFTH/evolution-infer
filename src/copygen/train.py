import argparse
import json
import math
import random
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from copygen import CopyGenHeads, MIN_COPY, MIN_MATCH, SuffixMatcher
from infer.train_utils import ROOT, load_backbone, save_checkpoint

def training_example(row):
  prompt = row["prompt_ids"]
  cot = row["cot_ids"]
  target = cot + row["output_ids"]
  if not target:
    return None

  matcher = SuffixMatcher(prompt, seg=0)
  matched, lengths = [], []
  for i, tok in enumerate(target):
    seg = 1 if i < len(cot) else 2
    target_end = len(cot) if seg == 1 else len(target)
    matched.append(matcher.longest)
    best_len = 0
    vis_len = len(matcher.tokens)
    for s in matcher.candidates():
      src_end = min(matcher.seg_ends[matcher.segs[s]], vis_len)
      limit = min(src_end - s, target_end - i)
      length = 0
      while length < limit and matcher.tokens[s + length] == target[i + length]:
        length += 1
      best_len = max(best_len, length)
    lengths.append(best_len)
    matcher.append(tok, seg)
  return prompt + target[:-1], len(prompt), matched, lengths

def train_loss(backbone, heads, example, device="cuda"):
  ids, p_len, matched, lengths = example
  tokens = torch.tensor([ids], device=device)
  with torch.no_grad():
    hidden = backbone(tokens, use_cache=False).last_hidden_state[0, p_len - 1 :]

  m = torch.tensor(matched, device=device)
  l = torch.tensor(lengths, device=device)
  feat = heads.features(hidden, m)
  copy = (m >= MIN_MATCH) & (l >= MIN_COPY)
  trig_loss = F.cross_entropy(heads.trigger_head(feat).float(), copy.long())
  len_loss = F.smooth_l1_loss(
    heads.log_length(feat[copy]).squeeze(-1), l[copy].float().log(), beta=1.0,
  ) if copy.any() else trig_loss.new_zeros(())
  return trig_loss, len_loss

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/copygen_code.pt",
  )
  p.add_argument("--limit", type=int)
  p.add_argument("--epochs", type=int, default=1)
  p.add_argument("--grad-accum", type=int, default=16)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--len-weight", type=float, default=1.0)
  args = p.parse_args()

  with args.data.open(encoding="utf-8") as f:
    examples = [
      e for e in (
        training_example(r) for r in islice(map(json.loads, f), args.limit)
      ) if e
    ]
  if not examples:
    raise ValueError("No training examples found")
  pos = sum(
    m >= MIN_MATCH and l >= MIN_COPY
    for _, _, matched, lengths in examples for m, l in zip(matched, lengths)
  )
  neg = sum(len(matched) for _, _, matched, _ in examples) - pos
  print(f"rows={len(examples)} copy={pos} gen={neg}", flush=True)

  torch.manual_seed(42)
  rng = random.Random(42)
  backbone = load_backbone(args.model)
  heads = CopyGenHeads(backbone.config.hidden_size).to("cuda").train()
  params = list(heads.parameters())
  opt = torch.optim.AdamW(params, lr=args.lr)
  steps = args.epochs * math.ceil(len(examples) / args.grad_accum)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  step = 0
  for _ in range(args.epochs):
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
      if step == 1 or step % 10 == 0 or step == steps:
        save_checkpoint(heads, args.output)

if __name__ == "__main__":
  main()
