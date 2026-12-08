import argparse
from dataclasses import replace
import json
import math
import random
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from evo_infer.dspark import DSparkModel
from evo_infer.params import DSpark
from .utils import ROOT, load_backbone, prefill_hidden, save_checkpoint

def dspark_loss(draft_logits, conf_probs, target_logits, target_tokens, params):
  d = params.dspark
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
  weights = (-weights.float() / d.loss_decay_gamma).exp()
  loss = ce_loss + d.tv_weight * tv_loss + d.conf_weight * conf_loss
  return (loss * (weights / weights.sum())).sum(dim=1).mean()

def training_example(row, block_size):
  prompt = row["prompt_ids"]
  tokens = prompt + row["cot_ids"] + row["output_ids"]
  # Each anchor needs a cached predecessor and a full future draft block.
  anchors = range(max(1, len(prompt)), len(tokens) - block_size)
  return (tokens, anchors) if anchors else None

def _load_examples(path, block_size, limit):
  with path.open(encoding="utf-8") as f:
    return [
      ex for row in islice(map(json.loads, f), limit)
      if (ex := training_example(row, block_size)) is not None
    ]

def _autocast(device, target):
  dtype = target.lm_head.weight.dtype
  return torch.autocast(
    device.type, dtype=dtype, enabled=dtype != torch.float32,
  )

@torch.no_grad()
def _run_target(target, example, rng, num_anchors, params, device):
  block_size = params.dspark.block_size
  tokens, candidates = example
  anchors = rng.sample(candidates, min(num_anchors, len(candidates)))
  ids = torch.tensor(tokens[:max(anchors) + block_size + 1], device=device)
  anchors = torch.tensor(anchors, device=device)
  steps = anchors[:, None] + torch.arange(block_size, device=device)
  hidden, selected = prefill_hidden(target, ids[:-1])
  target_logits = target.lm_head(hidden[steps])
  return selected, anchors, ids[anchors], ids[steps + 1], target_logits

def train_loss(target, drafter, example, rng, num_anchors):
  params = drafter.params
  device = drafter.embed_proj.weight.device
  selected, anchors, anchor_toks, target_tokens, target_logits = _run_target(
    target, example, rng, num_anchors, params, device,
  )
  with _autocast(device, target):
    draft_logits, conf_probs = drafter.forward_train(
      selected, anchors, anchor_toks, target_tokens,
      target.model.embed_tokens, target.lm_head,
    )
  return dspark_loss(
    draft_logits, conf_probs, target_logits, target_tokens, params,
  )

def fit_sts_temperatures(conf_logits, accept_labels, steps=200, lr=0.05):
  conf_logits = conf_logits.float()
  accept_labels = accept_labels.float()
  block_size = conf_logits.size(1)
  temps = torch.ones(block_size, device=conf_logits.device)
  prefix_surv = accept_labels.cumprod(dim=1)
  prev = torch.ones_like(prefix_surv[:, 0])
  for k in range(block_size):
    log_t = torch.zeros((), device=conf_logits.device, requires_grad=True)
    opt = torch.optim.Adam([log_t], lr=lr)
    target = prefix_surv[:, k]
    for _ in range(steps):
      opt.zero_grad()
      p_k = (conf_logits[:, k] / log_t.exp()).sigmoid()
      surv = (prev * p_k).clamp(1e-6, 1.0 - 1e-6)
      F.binary_cross_entropy(surv, target).backward()
      opt.step()
    t_k = log_t.exp().detach()
    temps[k] = t_k
    prev = prev * (conf_logits[:, k] / t_k).sigmoid()
  return temps

@torch.no_grad()
def calibrate_sts(target, drafter, examples, rng, num_anchors):
  drafter.eval()
  params = drafter.params
  device = drafter.embed_proj.weight.device
  all_logits, all_accepts = [], []
  for example in examples:
    selected, anchors, anchor_toks, _, target_logits = _run_target(
      target, example, rng, num_anchors, params, device,
    )
    with _autocast(device, target):
      anchor_emb = drafter.embed_proj(target.model.embed_tokens(anchor_toks))
      h = drafter.backbone.forward_train_seq(selected, anchor_emb, anchors)
      picks, m, _ = drafter.rollout(h, anchor_toks, target.lm_head, 0.0)
      all_logits.append(drafter.conf_head.logits(h, m))
    all_accepts.append((picks == target_logits.argmax(dim=-1)).float())
  temps = fit_sts_temperatures(
    torch.cat(all_logits, dim=0), torch.cat(all_accepts, dim=0),
  )
  drafter.conf_head.temps.copy_(temps)
  return temps

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  p.add_argument("--val-data", type=Path, default=None)
  p.add_argument("--output", type=Path, default=ROOT / "checkpoints/dspark.pt")
  p.add_argument("--limit", type=int)
  p.add_argument("--epochs", type=int, default=1)
  p.add_argument("--grad-accum", type=int, default=16)
  p.add_argument("--anchors", type=int, default=8)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument(
    "--markov-type", default="vanilla", choices=("vanilla", "gated", "rnn"),
  )
  args = p.parse_args()
  dspark_cfg = DSpark(markov_type=args.markov_type)

  examples = _load_examples(args.data, dspark_cfg.block_size, args.limit)
  assert examples, "No training examples with a full draft block found"
  print(f"rows={len(examples)}", flush=True)

  torch.manual_seed(42)
  rng = random.Random(42)
  target = load_backbone(args.model)
  params = replace(target.params, dspark=dspark_cfg)
  drafter = DSparkModel(params).to("cuda").train()
  train_params = list(drafter.parameters())
  opt = torch.optim.AdamW(train_params, lr=args.lr)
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
      torch.nn.utils.clip_grad_norm_(train_params, 1.0)
      opt.step()
      sched.step()
      step += 1
      print(
        f"step {step}/{steps} loss={total.item() / len(batch):.4f}", flush=True,
      )
      if step == 1 or step % 10 == 0 or step == steps:
        save_checkpoint(drafter, args.output)
  if args.val_data is not None:
    val_examples = _load_examples(
      args.val_data, dspark_cfg.block_size, args.limit,
    )
    if val_examples:
      temps = calibrate_sts(target, drafter, val_examples, rng, args.anchors)
      print(f"sts_temps={temps.tolist()}", flush=True)
      save_checkpoint(drafter, args.output)

if __name__ == "__main__":
  main()
