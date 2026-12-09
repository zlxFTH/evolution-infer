import argparse
from dataclasses import replace
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from evo_infer.dspark import DSparkModel
from evo_infer.params import DSpark
from .utils.common import (
  ROOT, SEED, load_backbone, load_jsonl, prefill_hidden, save_checkpoint,
)

def dspark_loss(draft_logits, conf_probs, target_logits, target_tokens, params):
  d = params.dspark
  draft_logits = draft_logits.float()
  tv = 0.5 * (
    draft_logits.softmax(-1) - target_logits.detach().float().softmax(-1)
  ).abs().sum(-1)
  conf = F.binary_cross_entropy(
    conf_probs.float(), (1 - tv).clamp(0, 1).detach(), reduction="none",
  )
  ce = F.cross_entropy(
    draft_logits.transpose(1, 2), target_tokens, reduction="none",
  )
  w = (-torch.arange(draft_logits.size(1), device=draft_logits.device).float()
       / d.loss_decay_gamma).exp()
  loss = ce + d.tv_weight * tv + d.conf_weight * conf
  return (loss * (w / w.sum())).sum(1).mean()

def training_example(row, block_size):
  prompt = row["prompt_ids"]
  tokens = prompt + row["cot_ids"] + row["output_ids"]
  anchors = range(max(1, len(prompt)), len(tokens) - block_size)
  return (tokens, anchors) if anchors else None

def _load_examples(path, block_size, limit):
  return [
    ex for row in load_jsonl(path, limit)
    if (ex := training_example(row, block_size)) is not None
  ]

def _autocast(device, target):
  dt = target.lm_head.weight.dtype
  return torch.autocast(device.type, dtype=dt, enabled=dt != torch.float32)

@torch.no_grad()
def _run_target(target, example, rng, num_anchors, params, device):
  k = params.dspark.block_size
  tokens, cands = example
  anchors = rng.sample(cands, min(num_anchors, len(cands)))
  ids = torch.tensor(tokens[:max(anchors) + k + 1], device=device)
  anchors = torch.tensor(anchors, device=device)
  steps = anchors[:, None] + torch.arange(k, device=device)
  hidden, selected = prefill_hidden(target, ids[:-1])
  return selected, anchors, ids[anchors], ids[steps + 1], target.lm_head(
    hidden[steps],
  )

def train_loss(target, drafter, example, rng, num_anchors):
  params = drafter.params
  dev = drafter.embed_proj.weight.device
  selected, anchors, a_toks, t_toks, t_logits = _run_target(
    target, example, rng, num_anchors, params, dev,
  )
  with _autocast(dev, target):
    d_logits, conf = drafter.forward_train(
      selected, anchors, a_toks, t_toks,
      target.model.embed_tokens, target.lm_head,
    )
  return dspark_loss(d_logits, conf, t_logits, t_toks, params)

def fit_sts_temperatures(conf_logits, accept_labels, steps=200, lr=0.05):
  logits, labels = conf_logits.float(), accept_labels.float()
  dev = logits.device
  temps = torch.ones(logits.size(1), device=dev)
  prefix_surv = labels.cumprod(1)
  prev = torch.ones_like(prefix_surv[:, 0])
  for k in range(logits.size(1)):
    log_t = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.Adam([log_t], lr=lr)
    for _ in range(steps):
      opt.zero_grad()
      surv = (prev * (logits[:, k] / log_t.exp()).sigmoid()).clamp(
        1e-6, 1 - 1e-6,
      )
      F.binary_cross_entropy(surv, prefix_surv[:, k]).backward()
      opt.step()
    temps[k] = log_t.exp().detach()
    prev = prev * (logits[:, k] / temps[k]).sigmoid()
  return temps

@torch.no_grad()
def calibrate_sts(target, drafter, examples, rng, num_anchors):
  drafter.eval()
  params, dev = drafter.params, drafter.embed_proj.weight.device
  all_logits, all_acc = [], []
  for ex in examples:
    selected, anchors, a_toks, _, t_logits = _run_target(
      target, ex, rng, num_anchors, params, dev,
    )
    with _autocast(dev, target):
      emb = drafter.embed_proj(target.model.embed_tokens(a_toks))
      h = drafter.backbone.forward_train_seq(selected, emb, anchors)
      picks, m, _ = drafter.rollout(h, a_toks, target.lm_head, 0.0)
      all_logits.append(drafter.conf_head.logits(h, m))
    all_acc.append((picks == t_logits.argmax(-1)).float())
  temps = fit_sts_temperatures(torch.cat(all_logits), torch.cat(all_acc))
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
  cfg = DSpark(markov_type=args.markov_type)
  examples = _load_examples(args.data, cfg.block_size, args.limit)
  assert examples, "No training examples with a full draft block found"
  print(f"rows={len(examples)}", flush=True)

  torch.manual_seed(SEED)
  rng = random.Random(SEED)
  target = load_backbone(args.model)
  drafter = DSparkModel(replace(target.params, dspark=cfg)).to("cuda").train()
  train_params = list(drafter.parameters())
  opt = torch.optim.AdamW(train_params, lr=args.lr)
  steps = args.epochs * math.ceil(len(examples) / args.grad_accum)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  step = 0
  for _ in range(args.epochs):
    rng.shuffle(examples)
    for i in range(0, len(examples), args.grad_accum):
      batch = examples[i : i + args.grad_accum]
      opt.zero_grad(set_to_none=True)
      total = torch.zeros((), device="cuda")
      for ex in batch:
        loss = train_loss(target, drafter, ex, rng, args.anchors)
        (loss / len(batch)).backward()
        total += loss.detach()
      torch.nn.utils.clip_grad_norm_(train_params, 1.0)
      opt.step()
      sched.step()
      step += 1
      print(f"step {step}/{steps} loss={total.item() / len(batch):.4f}",
            flush=True)
      if step == 1 or step % 10 == 0 or step == steps:
        save_checkpoint(drafter, args.output)
  if args.val_data is not None:
    val = _load_examples(args.val_data, cfg.block_size, args.limit)
    if val:
      temps = calibrate_sts(target, drafter, val, rng, args.anchors)
      print(f"sts_temps={temps.tolist()}", flush=True)
      save_checkpoint(drafter, args.output)

if __name__ == "__main__":
  main()
