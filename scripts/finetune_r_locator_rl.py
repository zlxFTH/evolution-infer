import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import copy
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evo_infer.l_locator import LLocator
from evo_infer.l_locator.attn import SCORE_CHUNK
from evo_infer.l_locator.index import StartIndex
from evo_infer.params import Model, Params
from evo_infer.r_locator import RLocator
from scripts.build_cache import DATASET_DIR, build_cache, load_split_rows
from train.l_locator.train import (
  MAX_POS_PER_ROW, MIN_NEG_PER_ROW, _has_copy, l_forward_scores, l_project_kv,
  match_length, prompt_length,
)
from train.r_locator.train import R_LABEL_BATCH_SIZE, r_forward_scores
from train.utils.common import (
  CACHE_DIR, GRAD_CLIP, SEED, gpu_autocast, model_device, save_checkpoint,
  save_report,
)
from train.utils.data import conversation_spans, copy_positions
from train.utils.features import prefetch_items
from train.utils.locator import LocatorDataset, backward_chunks, encode_inputs

def _bf16_l(ckpt_path, d_model, threshold):
  p = Params(model=Model(hidden_size=d_model))
  p.l_locator.start_threshold = threshold
  loc = LLocator(p).cuda().bfloat16().eval()
  state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
  loc.load_state_dict(state)
  loc.prepare()
  for par in loc.parameters():
    par.requires_grad_(False)
  return loc

def _bf16_r(locator, threshold):
  p = copy.deepcopy(locator.params)
  p.r_locator.stop_threshold = threshold
  p.r_locator.early_abort = True
  ev = RLocator(p).cuda().bfloat16().eval()
  ev.load_state_dict(locator.state_dict())
  ev.prepare()
  return ev

def _r_rl_labels(row, rng, min_copy, neg_mult):
  tokens, spans, copy_segs = conversation_spans(row)
  pos_ts, hard_ts = set(), set()
  for t, l, r in copy_positions(copy_segs, min_copy):
    pos_ts.add(t)
    end = t + (r - l)
    hard_ts.update(range(end - min_copy + 1, end + 1))

  positions = defaultdict(list)
  for pos, tok in enumerate(tokens):
    positions[tok].append(pos)

  pos, hard_pool, ord_pool = [], [], []
  for start, end in spans:
    for t in range(start, end):
      ps = positions[tokens[t]]
      if ps[0] > t - min_copy:
        continue
      if t in pos_ts:
        if _has_copy(tokens, ps, t, end, min_copy):
          pos.append((t, end, 1))
      elif t in hard_ts:
        if not _has_copy(tokens, ps, t, end, min_copy):
          hard_pool.append((t, end, 0))
      else:
        ord_pool.append((t, end))

  if len(pos) > MAX_POS_PER_ROW:
    pos = rng.sample(pos, MAX_POS_PER_ROW)

  num_neg = max(len(pos), MIN_NEG_PER_ROW) * neg_mult
  num_hard = min(len(hard_pool), num_neg // 2)
  rng.shuffle(hard_pool)
  neg = hard_pool[: num_hard]

  need = num_neg - len(neg)
  if need > 0 and ord_pool:
    rng.shuffle(ord_pool)
    for t, end in ord_pool:
      if not _has_copy(tokens, positions[tokens[t]], t, end, min_copy):
        neg.append((t, end, 0))
        if len(neg) >= num_neg:
          break

  if len(neg) < num_neg and len(hard_pool) > num_hard:
    neg.extend(hard_pool[num_hard : num_hard + num_neg - len(neg)])
  return tokens, pos + neg

def make_r_rl_item(min_copy, neg_mult):
  def build(row, rng):
    tokens, labels = _r_rl_labels(row, rng, min_copy, neg_mult)
    if not labels:
      return None
    p_len = prompt_length(row)
    index = StartIndex(tokens[: p_len], min_copy)
    cands = [None] * len(labels)
    for i in sorted(range(len(labels)), key=lambda idx: labels[idx][0]):
      t = labels[i][0]
      index.extend(tokens[index.t : t])
      raw = index.candidates(tokens[t])
      cands[i] = ([p for p, _ in raw], [o for _, o in raw])
    return {"tokens": tokens, "labels": labels, "candidates": cands}

  return build

@torch.no_grad()
def extract_triggers(l_loc, source, tokens, labels, cands, th_logit):
  dev = model_device(l_loc)
  x, q_all = encode_inputs(l_loc, source, tokens, labels)
  with gpu_autocast(dev):
    k_all, v_all = l_project_kv(l_loc, x, 0)

  triggers = []
  for i, ((t, turn_end, _), (ps, ovs)) in enumerate(zip(labels, cands)):
    if not ps:
      continue
    q = q_all[i : i + 1]
    k, v = k_all[: t], v_all[: t]
    best_s, best_p = -math.inf, ps[0]
    with gpu_autocast(dev):
      for off in range(0, len(ps), SCORE_CHUNK):
        p_c = torch.tensor(
          ps[off : off + SCORE_CHUNK], dtype=torch.long, device=dev,
        )
        o_c = torch.tensor(
          ovs[off : off + SCORE_CHUNK], dtype=torch.long, device=dev,
        )
        t_c = p_c.new_full(p_c.shape, t)
        sc = l_forward_scores(l_loc, k, v, p_c, o_c, t_c, q)
        idx = int(sc.argmax().item())
        val = float(sc[idx].item())
        if val > best_s:
          best_s, best_p = val, ps[off + idx]
    if best_s > th_logit:
      m = match_length(tokens, best_p, t, min(t - best_p, turn_end - t))
      if m >= 1:
        triggers.append((t, best_p, m))
  return triggers

def _util(k, m, min_abort, cost_ratio, undo_cost, short_pen):
  if k < min_abort:
    return 0.0
  undo = 1.0 if k > m else 0.0
  denom = 1.0 + cost_ratio * (k - 1) + undo_cost * undo
  val = math.log(float(min(k, m)) / denom)
  return val - short_pen if m < min_abort else val

def _bellman(s, u_stop, u_cont):
  p = torch.sigmoid(s.float())
  return -(p * u_stop + (1.0 - p) * u_cont).mean()

def _bern_kl(s, ref_s):
  sf, rf = s.float(), ref_s.float()
  p = torch.sigmoid(sf)
  kl = (
    p * (F.logsigmoid(sf) - F.logsigmoid(rf))
    + (1.0 - p) * (F.logsigmoid(-sf) - F.logsigmoid(-rf))
  )
  return kl.mean()

def r_rl_loss(
  locator, ref_locator, x, ref_x, triggers, q, ref_q,
  cost_ratio, undo_cost, short_pen, kl_beta,
):
  min_copy = locator.params.spec.min_copy
  min_abort = locator.params.r_locator.min_abort_len
  dev = x.device
  rl_loss = x.new_zeros((), dtype=torch.float32)
  kl_loss = x.new_zeros((), dtype=torch.float32)

  for i, (t, l, m) in enumerate(triggers):
    end = min(l + max(m, min_copy) + 1, t)
    if end - l < 2:
      continue
    s = r_forward_scores(locator, x, l, end, q[i : i + 1])
    with torch.no_grad():
      ref_s = r_forward_scores(ref_locator, ref_x, l, end, ref_q[i : i + 1])
    n_s = len(s)

    if m < min_abort:
      ab_hi = min(min_abort, n_s)
      if m < ab_hi:
        u_c = _util(min_abort, m, min_abort, cost_ratio, undo_cost, short_pen)
        rl_loss = rl_loss + _bellman(s[m : ab_hi], 0.0, u_c)
      if n_s > min_abort:
        ks = range(min_abort, n_s)
        u_s = torch.tensor(
          [
            _util(k, m, min_abort, cost_ratio, undo_cost, short_pen)
            for k in ks
          ],
          dtype=torch.float32, device=dev,
        )
        u_c = torch.tensor(
          [
            _util(k + 1, m, min_abort, cost_ratio, undo_cost, short_pen)
            for k in ks
          ],
          dtype=torch.float32, device=dev,
        )
        rl_loss = rl_loss + _bellman(s[min_abort :], u_s, u_c)
      continue

    pre_hi = min(min_abort, n_s)
    u_m = _util(m, m, min_abort, cost_ratio, undo_cost, short_pen)
    if pre_hi > 1:
      rl_loss = rl_loss + _bellman(s[1 : pre_hi], 0.0, u_m)

    k_hi = min(m, n_s - 1)
    if k_hi >= min_abort:
      ks = range(min_abort, k_hi + 1)
      u_s = torch.tensor(
        [_util(k, m, min_abort, cost_ratio, undo_cost, short_pen) for k in ks],
        dtype=torch.float32, device=dev,
      )
      u_c = torch.tensor(
        [
          _util(
            m + 1 if k == m else m, m, min_abort, cost_ratio, undo_cost,
            short_pen,
          )
          for k in ks
        ],
        dtype=torch.float32, device=dev,
      )
      rl_loss = rl_loss + _bellman(s[min_abort : k_hi + 1], u_s, u_c)

    if k_hi >= min_copy:
      kl_loss = kl_loss + _bern_kl(
        s[min_copy : k_hi + 1], ref_s[min_copy : k_hi + 1],
      )

  return {"rl": rl_loss, "kl": kl_beta * kl_loss}

@torch.no_grad()
def eval_r_rl(
  r_eval, l_eval, val_items, min_copy, neg_mult, l_th,
  cost_ratio, undo_cost, short_pen, thresholds=(0.3, 0.4, 0.5, 0.6),
):
  r_eval.eval()
  dev = model_device(r_eval)
  min_abort = r_eval.params.r_locator.min_abort_len
  rng = random.Random(SEED)
  make_item = make_r_rl_item(min_copy, neg_mult)
  l_logit = math.log(l_th / (1.0 - l_th))
  th_t = torch.tensor(
    [math.log(p / (1.0 - p)) for p in thresholds], device=dev,
  )[:, None]
  stats = [Counter() for _ in thresholds]

  for row, source in prefetch_items(val_items):
    item = make_item(row, rng)
    if item is None:
      continue
    trigs = extract_triggers(
      l_eval, source, item["tokens"], item["labels"], item["candidates"],
      l_logit,
    )
    if not trigs:
      continue
    x, q_all = encode_inputs(r_eval, source, item["tokens"], trigs)
    with gpu_autocast(dev):
      for i, (t, l, m) in enumerate(trigs):
        end = min(l + max(m, min_copy) + 32, t)
        s = r_forward_scores(r_eval, x, l, end, q_all[i : i + 1])[1 :]
        if s.numel():
          hits = s[None, :] > th_t
          ks = torch.where(
            hits.any(dim=1), 1 + hits.int().argmax(dim=1), 1 + s.numel(),
          ).tolist()
        else:
          ks = [1] * len(thresholds)

        for k, c in zip(ks, stats):
          c["n"] += 1
          c["u"] += _util(k, m, min_abort, cost_ratio, undo_cost, short_pen)
          if m < min_abort:
            c["n01"] += 1
            c["ab01"] += int(k < min_abort)
          elif m < min_copy:
            c["n34"] += 1
            c["pass34"] += int(k >= min_abort)
          else:
            c["n5p"] += 1
            if k < min_abort:
              c["ab5p"] += 1
            else:
              c["surv5p"] += 1
              c["acc5p"] += min(k, m)
              c["true5p"] += m
              c["waste5p"] += max(k - m, 0)

  rows = []
  best_p, best_u = thresholds[0], -math.inf
  for p, c in zip(thresholds, stats):
    n = max(c["n"], 1)
    ab01 = c["ab01"] / max(c["n01"], 1)
    p34 = c["pass34"] / max(c["n34"], 1)
    fab5 = c["ab5p"] / max(c["n5p"], 1)
    sv = max(c["surv5p"], 1)
    acc5, tru5, wst5 = c["acc5p"] / sv, c["true5p"] / sv, c["waste5p"] / sv
    mu = c["u"] / n
    print(
      f"p={p:.2f} n={n:5d} abort01={ab01:.3f} pass34={p34:.3f} "
      f"fabort5p={fab5:.3f} acc5p={acc5:4.1f}/{tru5:<4.1f} "
      f"waste={wst5:4.1f} mean_u={mu:+.4f}",
      flush=True,
    )
    rows.append({
      "threshold": p, "n": c["n"], "abort_01": ab01, "pass_34": p34,
      "false_abort_5p": fab5, "acc_5p": acc5, "true_5p": tru5,
      "waste_5p": wst5, "mean_u": mu,
    })
    if mu > best_u:
      best_u, best_p = mu, p
  return best_p, best_u, rows

def main():
  defaults = Params()
  b = defaults.scheduler.max_seqs
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--l-ckpt", type=Path, default=ROOT / "checkpoints/l_locator_rl.pt",
  )
  p.add_argument(
    "--init", type=Path, default=ROOT / "checkpoints/r_locator_ft_v2.pt",
  )
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/r_locator_rl.pt",
  )
  p.add_argument(
    "--report", type=Path,
    default=ROOT / "results/finetune_r_locator_rl_report.json",
  )
  p.add_argument("--epochs", type=int, default=3)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--workers", type=int, default=12)
  p.add_argument("--lr", type=float, default=3e-5)
  p.add_argument("--kl-beta", type=float, default=0.1)
  p.add_argument("--short-penalty", type=float, default=1.5)
  p.add_argument("--neg-mult", type=int, default=4)
  p.add_argument("--l-threshold", type=float, default=0.5)
  p.add_argument(
    "--cost-ratio", type=float, default=b * defaults.spec.verify_cost,
  )
  p.add_argument(
    "--undo-cost", type=float, default=b * defaults.spec.undo_cost,
  )
  p.add_argument("--limit", type=int)
  p.add_argument("--skip-baseline", action="store_true")
  p.add_argument("--eval-last-only", action="store_true")
  args = p.parse_args()

  assert args.l_ckpt.is_file(), f"missing l_ckpt: {args.l_ckpt}"
  assert args.init.is_file(), f"missing init checkpoint: {args.init}"
  torch.manual_seed(SEED)
  train0 = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1 = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  params = Params(model=Model(hidden_size=d_model))
  params.r_locator.early_abort = True
  init_state = torch.load(args.init, map_location="cpu", weights_only=True)

  l_eval = _bf16_l(args.l_ckpt, d_model, args.l_threshold)
  locator = RLocator(params).cuda()
  locator.load_state_dict(init_state)
  ref_locator = RLocator(params).cuda().eval()
  ref_locator.load_state_dict(init_state)
  for par in ref_locator.parameters():
    par.requires_grad_(False)

  dev = model_device(locator)
  min_copy = params.spec.min_copy
  l_logit = math.log(args.l_threshold / (1.0 - args.l_threshold))
  make_item = make_r_rl_item(min_copy, args.neg_mult)
  shards = (train0, train1)
  steps_ep = (
    math.ceil(len(train0) / args.grad_accum)
    + math.ceil(len(train1) / args.grad_accum)
  )
  total_steps = args.epochs * steps_ep
  opt = torch.optim.AdamW(locator.parameters(), lr=args.lr)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

  best_u, best_ep, best_th = -math.inf, 0, 0.3
  base_rows = None
  if not args.skip_baseline:
    print("=== BASELINE (r_locator_ft_v2, early_abort=True) ===", flush=True)
    best_th, best_u, base_rows = eval_r_rl(
      _bf16_r(locator, 0.3), l_eval, val_items, min_copy, args.neg_mult,
      args.l_threshold, args.cost_ratio, args.undo_cost, args.short_penalty,
    )
    save_checkpoint(locator, args.output)

  report = {
    "config": {
      "seed": SEED, "l_ckpt": str(args.l_ckpt), "init": str(args.init),
      "output": str(args.output), "epochs": args.epochs,
      "grad_accum": args.grad_accum, "lr": args.lr, "kl_beta": args.kl_beta,
      "short_penalty": args.short_penalty, "neg_mult": args.neg_mult,
      "l_threshold": args.l_threshold, "cost_ratio": args.cost_ratio,
      "undo_cost": args.undo_cost,
    },
    "baseline_valid": base_rows,
    "train_steps": [],
    "val_epochs": [],
  }
  save_report(args.report, report)

  step = 0
  t_start = time.perf_counter()

  def flush(batch, epoch, shard_id):
    nonlocal step
    trig_items = []
    for it in batch:
      if it is None:
        continue
      trigs = extract_triggers(
        l_eval, it["hidden_source"], it["tokens"], it["labels"],
        it["candidates"], l_logit,
      )
      if trigs:
        trig_items.append((it, trigs))

    n = sum(len(tr) for _, tr in trig_items)
    if not n:
      return
    totals = Counter()
    opt.zero_grad(set_to_none=True)
    for it, trigs in trig_items:
      x, q = encode_inputs(locator, it["hidden_source"], it["tokens"], trigs)
      with torch.no_grad(), gpu_autocast(dev):
        ref_x, ref_q = encode_inputs(
          ref_locator, it["hidden_source"], it["tokens"], trigs,
        )
      bs = min(R_LABEL_BATCH_SIZE, len(trigs))
      totals.update(backward_chunks(
        x, q, trigs, n, bs,
        lambda f, y, qc, sl: r_rl_loss(
          locator, ref_locator, f, ref_x, y, qc, ref_q[sl],
          args.cost_ratio, args.undo_cost, args.short_penalty, args.kl_beta,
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
      "step": step, "epoch": epoch + 1, "shard": shard_id, "n_trig": n,
      "loss": round(loss_v, 6), "rl": round(rl_v, 6), "kl": round(kl_v, 6),
      "lr": lr, "elapsed_s": round(time.perf_counter() - t_start, 2),
    })
    if step == 1 or step % 20 == 0 or step == total_steps:
      print(
        f"[ep {epoch + 1}/{args.epochs} s{shard_id}] "
        f"step {step}/{total_steps} n={n} loss={loss_v:.4f} rl={rl_v:.4f} "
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

    print(f"=== EPOCH {epoch + 1}/{args.epochs} VAL ===", flush=True)
    th, mu, rows = eval_r_rl(
      _bf16_r(locator, 0.3), l_eval, val_items, min_copy, args.neg_mult,
      args.l_threshold, args.cost_ratio, args.undo_cost, args.short_penalty,
    )
    tot_sec = time.perf_counter() - ep_t0
    print(
      f"[epoch {epoch + 1}/{args.epochs}] time={tot_sec:.1f}s "
      f"best_th={th:.2f} mean_u={mu:+.4f}",
      flush=True,
    )
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(tot_sec, 1),
      "best_th": th, "best_mean_u": mu, "thresholds": rows,
    })
    if mu > best_u:
      best_u, best_ep, best_th = mu, epoch + 1, th
      save_checkpoint(locator, args.output)
    report["best_epoch"] = best_ep
    report["best_threshold"] = best_th
    report["best_mean_u"] = best_u
    save_report(args.report, report)

  print(
    f"[done] best_ep={best_ep} best_th={best_th:.2f} best_mean_u={best_u:+.4f}",
    flush=True,
  )

if __name__ == "__main__":
  main()
