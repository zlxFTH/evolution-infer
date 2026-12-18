import argparse
from collections import Counter
import copy
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evo_infer.l_locator import LLocator
from evo_infer.params import Model, Params
from scripts.build_cache import DATASET_DIR, build_cache, load_split_rows
from scripts.train_l_locator import _print_eval, eval_split
from train.l_locator.eval import format_row
from train.l_locator.train import (
  L_LABEL_BATCH_SIZE, l_forward_scores, l_project_kv, make_l_item,
)
from train.utils.common import (
  CACHE_DIR, GRAD_CLIP, SEED, gpu_autocast, model_device, save_checkpoint,
  save_report,
)
from train.utils.locator import LocatorDataset, backward_chunks, encode_inputs

def _bf16_eval(locator):
  p = copy.deepcopy(locator.params)
  p.l_locator.start_threshold = 0.5
  ev = LLocator(p).cuda().bfloat16().eval()
  ev.load_state_dict(locator.state_dict())
  ev.prepare()
  return ev

def _step_rewards(lens, min_copy, cost_ratio, undo_cost, dev):
  vals = []
  for m in lens:
    acc = m - 1
    d = max(acc, min_copy - 1)
    undo = 1.0 if acc < d else 0.0
    vals.append(float(m) / (1.0 + cost_ratio * d + undo_cost * undo))
  vals.append(1.0)
  return torch.tensor(vals, dtype=torch.float32, device=dev)

def l_rl_loss(
  locator, ref_locator, x, ref_k, ref_v, labels, q, ref_q, candidates,
  cost_ratio, undo_cost, kl_beta, neg_weight,
):
  min_copy = locator.params.spec.min_copy
  dev = x.device
  q_idx, pos, ov, ts, spans = [], [], [], [], []
  off = 0
  for i, ((t, _, _), (ps, ovs, _)) in enumerate(zip(labels, candidates)):
    n = len(ps)
    spans.append((off, off + n))
    if not n:
      continue
    q_idx.extend([i] * n)
    pos.extend(ps)
    ov.extend(ovs)
    ts.extend([t] * n)
    off += n

  if not pos:
    return {"rl": x.new_zeros(()), "kl": x.new_zeros(())}

  k, v = l_project_kv(locator, x, 0)
  pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
  ov_t = torch.tensor(ov, dtype=torch.long, device=dev)
  t_t = torch.tensor(ts, dtype=torch.long, device=dev)
  idx_t = torch.tensor(q_idx, dtype=torch.long, device=dev)
  scores = l_forward_scores(locator, k, v, pos_t, ov_t, t_t, q[idx_t])
  with torch.no_grad():
    ref_scores = l_forward_scores(
      ref_locator, ref_k, ref_v, pos_t, ov_t, t_t, ref_q[idx_t],
    )

  rl_loss = x.new_zeros((), dtype=torch.float32)
  kl_loss = x.new_zeros((), dtype=torch.float32)
  zero = x.new_zeros((1,), dtype=torch.float32)
  for (a, b), (_, _, ls) in zip(spans, candidates):
    if a == b:
      continue
    logits = torch.cat((scores[a : b].float(), zero))
    ref_lg = torch.cat((ref_scores[a : b].float(), zero))
    log_pi = F.log_softmax(logits, dim=0)
    log_ref = F.log_softmax(ref_lg, dim=0)
    pi = log_pi.exp()
    rew = _step_rewards(ls, min_copy, cost_ratio, undo_cost, dev)
    w = neg_weight if max(ls) < min_copy else 1.0
    rl_loss = rl_loss - w * (pi * rew.log()).sum()
    kl_loss = kl_loss + w * (pi * (log_pi - log_ref)).sum()
  return {"rl": rl_loss, "kl": kl_beta * kl_loss}

def main():
  defaults = Params()
  b = defaults.scheduler.max_seqs
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--init", type=Path, default=ROOT / "checkpoints/l_locator.pt",
  )
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/l_locator_rl.pt",
  )
  p.add_argument(
    "--report", type=Path,
    default=ROOT / "results/finetune_l_locator_rl_report.json",
  )
  p.add_argument("--epochs", type=int, default=3)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=3e-5)
  p.add_argument("--kl-beta", type=float, default=0.1)
  p.add_argument("--neg-weight", type=float, default=1.0)
  p.add_argument(
    "--cost-ratio", type=float, default=b * defaults.spec.verify_cost,
  )
  p.add_argument("--undo-cost", type=float, default=2.25)
  p.add_argument("--limit", type=int)
  p.add_argument("--skip-baseline", action="store_true")
  p.add_argument("--eval-last-only", action="store_true")
  args = p.parse_args()
  eval_undo = b * defaults.spec.undo_cost

  assert args.init.is_file(), f"missing init checkpoint: {args.init}"
  torch.manual_seed(SEED)
  train0 = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1 = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  params = Params(model=Model(hidden_size=d_model))
  init_state = torch.load(args.init, map_location="cpu", weights_only=True)

  locator = LLocator(params).cuda()
  locator.load_state_dict(init_state)
  ref_locator = LLocator(params).cuda().eval()
  ref_locator.load_state_dict(init_state)
  for par in ref_locator.parameters():
    par.requires_grad_(False)

  dev = model_device(locator)
  min_copy = params.spec.min_copy
  l_cfg = params.l_locator
  make_item = make_l_item(min_copy, l_cfg.right_window)
  shards = (train0, train1)
  steps_ep = (
    math.ceil(len(train0) / args.grad_accum)
    + math.ceil(len(train1) / args.grad_accum)
  )
  total_steps = args.epochs * steps_ep

  opt = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

  if args.skip_baseline:
    base_ov = None
    best_orc = -1.0
    best_ep = 0
  else:
    base_res = eval_split(
      _bf16_eval(locator), val_items, args.cost_ratio, eval_undo,
    )
    base_ov = base_res["by_domain"]["Overall"]
    _print_eval("BASELINE (p=0.50)", base_res)
    best_orc = base_ov["oracle_pct"]
    best_ep = 0
    save_checkpoint(locator, args.output)
  report = {
    "config": {
      "seed": SEED, "init": str(args.init), "output": str(args.output),
      "epochs": args.epochs, "grad_accum": args.grad_accum,
      "lr": args.lr, "kl_beta": args.kl_beta, "neg_weight": args.neg_weight,
      "cost_ratio": args.cost_ratio, "undo_cost": args.undo_cost,
    },
    "baseline_valid": base_ov,
    "train_steps": [],
    "val_epochs": [],
  }
  save_report(args.report, report)

  step = 0
  t_start = time.perf_counter()

  def flush(batch, epoch, shard_id):
    nonlocal step
    items = [it for it in batch if it is not None]
    n = sum(len(it["labels"]) for it in items)
    if not n:
      return
    totals = Counter()
    opt.zero_grad(set_to_none=True)
    for it in items:
      labels = it["labels"]
      x, q = encode_inputs(locator, it["hidden_source"], it["tokens"], labels)
      with torch.no_grad(), gpu_autocast(dev):
        ref_x, ref_q = encode_inputs(
          ref_locator, it["hidden_source"], it["tokens"], labels,
        )
        ref_k, ref_v = l_project_kv(ref_locator, ref_x, 0)
      bs = min(L_LABEL_BATCH_SIZE, len(labels))
      cands = it["candidates"]
      totals.update(backward_chunks(
        x, q, labels, n, bs,
        lambda f, y, qc, sl: l_rl_loss(
          locator, ref_locator, f, ref_k, ref_v, y, qc, ref_q[sl],
          cands[sl], args.cost_ratio, args.undo_cost,
          args.kl_beta, args.neg_weight,
        ),
      ))
    if not totals:
      return
    torch.nn.utils.clip_grad_norm_(locator.parameters(), GRAD_CLIP)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    step += 1
    rl_v = float(totals["rl"].item())
    kl_v = float(totals["kl"].item())
    loss_v = rl_v + kl_v
    report["train_steps"].append({
      "step": step, "epoch": epoch + 1, "shard": shard_id,
      "loss": round(loss_v, 6), "rl": round(rl_v, 6), "kl": round(kl_v, 6),
      "lr": lr, "elapsed_s": round(time.perf_counter() - t_start, 2),
    })
    if step == 1 or step % 20 == 0 or step == total_steps:
      print(
        f"[ep {epoch + 1}/{args.epochs} s{shard_id}] "
        f"step {step}/{total_steps} loss={loss_v:.4f} rl={rl_v:.4f} "
        f"kl={kl_v:.4f} lr={lr:.2e}",
        flush=True,
      )

  for epoch in range(args.epochs):
    ep_t0 = time.perf_counter()
    order = (0, 1) if epoch % 2 == 0 else (1, 0)
    for shard_id in order:
      shard_items, _ = build_cache(
        shards[shard_id], args.model, args.cache, f"train_shard{shard_id}",
        clean_dirs=(),
      )
      locator.train()
      ds = LocatorDataset(
        shard_items, make_item,
        SEED + (epoch * 2 + shard_id) * len(shard_items),
      )
      loader = DataLoader(
        ds, batch_size=None, shuffle=True, num_workers=args.workers,
        pin_memory=dev.type == "cuda",
        prefetch_factor=2 if args.workers else None,
      )
      buf = []
      for item in loader:
        buf.append(item)
        if len(buf) == args.grad_accum:
          flush(buf, epoch, shard_id)
          buf.clear()
      if buf:
        flush(buf, epoch, shard_id)

    ep_sec = time.perf_counter() - ep_t0
    is_last = epoch + 1 == args.epochs
    if args.eval_last_only and not is_last:
      save_checkpoint(locator, args.output)
      best_ep = epoch + 1
      print(
        f"[epoch {epoch + 1}/{args.epochs}] train_time={ep_sec:.1f}s "
        f"(eval skipped)",
        flush=True,
      )
      save_report(args.report, report)
      continue

    val_res = eval_split(
      _bf16_eval(locator), val_items, args.cost_ratio, eval_undo,
    )
    overall = val_res["by_domain"]["Overall"]
    tot_sec = time.perf_counter() - ep_t0
    print(
      f"[epoch {epoch + 1}/{args.epochs}] time={tot_sec:.1f}s "
      f"{format_row('VAL (p=0.50)', overall)}",
      flush=True,
    )
    if is_last:
      _print_eval(f"EPOCH {epoch + 1} (p=0.50)", val_res)
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(tot_sec, 1), **overall,
    })
    if overall["oracle_pct"] > best_orc:
      best_orc, best_ep = overall["oracle_pct"], epoch + 1
      save_checkpoint(locator, args.output)
    report["best_epoch"] = best_ep
    report["best_oracle_pct"] = best_orc
    save_report(args.report, report)

  print(
    f"[done] best_ep={best_ep} best_oracle_pct={best_orc * 100:.2f}%",
    flush=True,
  )

if __name__ == "__main__":
  main()
