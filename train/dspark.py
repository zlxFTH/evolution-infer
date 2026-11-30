import argparse
import json
import math
import random
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
  from .common import ROOT, save_checkpoint
else:
  from common import ROOT, save_checkpoint

from dspark import DSparkConfig, DSparkModel
from infer import LLM, load_model

def dspark_loss(draft_logits, conf_probs, target_logits, target_tokens, cfg):
  draft_logits = draft_logits.float()
  draft_probs = draft_logits.softmax(dim=-1)
  target_probs = target_logits.detach().float().softmax(dim=-1)
  tv_loss = 0.5 * (draft_probs - target_probs).abs().sum(dim=-1)
  soft_target = (1 - tv_loss).clamp(0, 1).detach()
  conf_loss = F.binary_cross_entropy(
    conf_probs.float(), soft_target, reduction="none",
  )
  ce_loss = F.cross_entropy(
    draft_logits.transpose(1, 2), target_tokens, reduction="none",
  )
  weights = torch.arange(draft_logits.size(1), device=draft_logits.device)
  weights = (-weights.float() / cfg.loss_decay_gamma).exp()
  loss = ce_loss + cfg.tv_weight * tv_loss + cfg.conf_weight * conf_loss
  return (loss * (weights / weights.sum())).sum(dim=1).mean()

def training_example(row, block_size):
  prompt = row["prompt_ids"]
  tokens = prompt + row["cot_ids"] + row["output_ids"]
  # Each anchor needs a cached predecessor and a full future draft block.
  anchors = range(max(1, len(prompt)), len(tokens) - block_size)
  return (tokens, anchors) if anchors else None

def train_loss(target, drafter, example, rng, num_anchors):
  tokens, candidates = example
  anchors = rng.sample(candidates, min(num_anchors, len(candidates)))
  cfg = drafter.cfg
  device = drafter.tok_emb.weight.device
  ids = torch.tensor(tokens[:max(anchors) + cfg.block_size + 1], device=device)
  anchors = torch.tensor(anchors, device=device)
  positions = torch.arange(ids.numel() - 1, device=device)
  steps = anchors[:, None] + torch.arange(cfg.block_size, device=device)
  with torch.no_grad():
    hidden, selected = target.model(
      positions, ids[:-1], None, hidden_layers=cfg.hidden_layers,
    )
    target_logits = target.lm_head(hidden[steps])
    # In decode the current token is sampled but still absent from the cache.
    anchor_hiddens = tuple(h[anchors - 1] for h in selected)
    del hidden, selected
  target_tokens = ids[steps + 1]
  dtype = target.lm_head.weight.dtype
  with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
    draft_logits, conf_probs = drafter.forward_train(
      anchor_hiddens, ids[anchors], target_tokens, target.lm_head,
    )
  return dspark_loss(
    draft_logits, conf_probs, target_logits, target_tokens, cfg,
  )

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  p.add_argument("--output", type=Path, default=ROOT / "checkpoints/dspark.pt")
  p.add_argument("--limit", type=int)
  p.add_argument("--epochs", type=int, default=1)
  p.add_argument("--grad-accum", type=int, default=16)
  p.add_argument("--anchors", type=int, default=8)
  p.add_argument("--lr", type=float, default=1e-4)
  args = p.parse_args()
  cfg = DSparkConfig()

  with args.data.open(encoding="utf-8") as f:
    examples = [
      ex for row in islice(map(json.loads, f), args.limit)
      if (ex := training_example(row, cfg.block_size)) is not None
    ]
  if not examples:
    raise ValueError("No training examples with a full draft block found")
  print(f"rows={len(examples)}", flush=True)

  torch.manual_seed(42)
  rng = random.Random(42)
  dtype = torch.get_default_dtype()
  try:
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
      target = LLM(chunked_gdn=True).eval().requires_grad_(False)
  finally:
    torch.set_default_dtype(dtype)
  load_model(target, args.model)
  drafter = DSparkModel(cfg).to("cuda").train()
  params = list(drafter.parameters())
  opt = torch.optim.AdamW(params, lr=args.lr)
  steps = args.epochs * math.ceil(len(examples) / args.grad_accum)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  step = 0
  for _ in range(args.epochs):
    rng.shuffle(examples)
    for i in range(0, len(examples), args.grad_accum):
      batch = examples[i:i + args.grad_accum]
      opt.zero_grad(set_to_none=True)
      total = torch.zeros((), device="cuda")
      for example in batch:
        loss = train_loss(target, drafter, example, rng, args.anchors)
        (loss / len(batch)).backward()
        total += loss.detach()
      torch.nn.utils.clip_grad_norm_(params, 1.0)
      opt.step()
      sched.step()
      step += 1
      print(
        f"step {step}/{steps} loss={total.item() / len(batch):.4f}", flush=True,
      )
      if step == 1 or step % 10 == 0 or step == steps:
        save_checkpoint(drafter, args.output)

if __name__ == "__main__":
  main()
