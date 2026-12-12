import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Dataset

from evo_infer.dspark import ConfidenceScheduler, DSparkModel
from evo_infer.params import DSpark, Model, Params
from scripts.build_cache import (
  DATASET_DIR, DISPLAY_NAMES, DOMAINS, build_cache, clean_cache_dirs,
  load_split_rows, model_cache_key,
)
from train.dspark import (
  dspark_loss, dual_loss_from_hidden, fit_sts_temperatures, load_frozen_heads,
  prefix_distill_loss, sample_prefix_spans, training_example, verify_head_loss,
)
from train.utils.common import CACHE_DIR, SEED, save_checkpoint
from train.utils.features import (
  HiddenExtractor, gpu_autocast, load_hidden, prefetch_items,
)
from train.utils.runner import GRAD_CLIP

class DSparkDataset(Dataset):
  def __init__(self, items, block_size):
    self.items      = items
    self.block_size = block_size

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, path = self.items[idx]
    ex = training_example(row, self.block_size)
    if ex is None:
      return None
    tokens, anchors, spans = ex
    selected = tuple(h.clone() for h in load_hidden(path, mmap=False))
    return {
      "tokens":   tokens,
      "anchors":  anchors,
      "spans":    spans,
      "selected": selected,
    }

def _save_report(path, report):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".json.tmp")
  tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  tmp.replace(path)

def _to_bf16_eval(drafter):
  bf16 = DSparkModel(drafter.params).cuda().bfloat16().eval()
  bf16.load_state_dict(drafter.state_dict())
  return bf16

def _summarize_eval(c, block_size):
  n_a = max(1, int(c["n_anchors"]))
  n_p = max(1, int(c["n_prefix"]))
  n_r = max(1, int(c["n_rows"]))
  acc = [round(c[f"acc_{k}"] / n_a, 4) for k in range(block_size)]
  surv = [round(c[f"surv_{k}"] / n_a, 4) for k in range(block_size)]
  return {
    "rows":         int(c["n_rows"]),
    "anchors":      int(c["n_anchors"]),
    "loss":         round(c["total_loss"] / n_r, 6),
    "block_loss":   round(c["block_loss"] / n_r, 6),
    "prefix_loss":  round(c["prefix_loss"] / n_r, 6),
    "verify_loss":  round(c["verify_loss"] / n_r, 6),
    "mat":          round(1.0 + c["full_accept"] / n_a, 4),
    "sched_mat":    round(c["sched_emit"] / n_a, 4),
    "sched_spd":    round(c["sched_emit"] / max(1e-9, c["sched_cost"]), 4),
    "acc_by_step":  acc,
    "surv_by_step": surv,
    "prefix_acc1":  round(c["prefix_hit"] / n_p, 4),
    "verify_tpr":   round(c["v_tp"] / n_p, 4),
    "verify_fpr2":  round(c["v_fp_rk2"] / n_p, 4),
    "verify_fpr_c": round(c["v_fp_ctx"] / n_p, 4),
  }

def _format_eval_row(name, s):
  return (
    f"{name:<18} loss={s['loss']:.4f} (blk={s['block_loss']:.4f} "
    f"pre={s['prefix_loss']:.4f} ver={s['verify_loss']:.4f}) "
    f"mat={s['mat']:.2f} spd={s['sched_spd']:.2f}x "
    f"acc1={s['acc_by_step'][0]:.3f} pre1={s['prefix_acc1']:.3f} "
    f"vTPR={s['verify_tpr']:.3f} vFPR2={s['verify_fpr2']:.3f} "
    f"vFPRc={s['verify_fpr_c']:.3f}"
  )

@torch.no_grad()
def _measure_bf16_latency(drafter, heads):
  dev  = next(drafter.parameters()).device
  cfg  = drafter.params.dspark
  ctx  = 2048
  k_c  = torch.zeros(
    1, ctx, cfg.num_kv_heads, cfg.head_dim, device=dev, dtype=torch.bfloat16,
  )
  v_c  = torch.zeros_like(k_c)
  kvs  = tuple((k_c, v_c) for _ in range(cfg.num_layers))
  clen = torch.tensor([ctx], dtype=torch.long, device=dev)
  anch = torch.tensor([1], dtype=torch.long, device=dev)
  pref = torch.ones(cfg.prefix_window + 1, dtype=torch.long, device=dev)
  for _ in range(5):
    drafter.draft(
      kvs, clen, anch, heads.embed_tokens, heads.lm_head, 0.0,
    )
    drafter.verify_prefix(kvs, ctx, pref, heads.embed_tokens, heads.lm_head)
  torch.cuda.synchronize()
  d_ms, p_ms = [], []
  for _ in range(30):
    t0 = time.perf_counter()
    drafter.draft(
      kvs, clen, anch, heads.embed_tokens, heads.lm_head, 0.0,
    )
    torch.cuda.synchronize()
    d_ms.append((time.perf_counter() - t0) * 1000.0)
    t0 = time.perf_counter()
    drafter.verify_prefix(kvs, ctx, pref, heads.embed_tokens, heads.lm_head)
    torch.cuda.synchronize()
    p_ms.append((time.perf_counter() - t0) * 1000.0)
  d_ms.sort()
  p_ms.sort()
  return {
    "draft_8_p50_ms":  round(d_ms[len(d_ms) // 2], 3),
    "prefix_64_p50_ms": round(p_ms[len(p_ms) // 2], 3),
  }

@torch.no_grad()
def eval_split(
  drafter, heads, items, num_anchors, num_prefixes,
  collect_sts=False, measure_latency=False,
):
  drafter.eval()
  params = drafter.params
  d      = params.dspark
  k      = d.block_size
  dev    = next(drafter.parameters()).device
  sched  = ConfidenceScheduler(d.verify_cost_ratio, d.replay_cost, None)
  rng    = random.Random(SEED)

  by_dom, overall = defaultdict(Counter), Counter()
  sts_logits, sts_acc = [], []

  for row, source in prefetch_items(items):
    ex = training_example(row, k)
    if ex is None:
      continue
    tokens, anchors_pool, spans = ex
    selected = load_hidden(source, tokens[:-1])
    dom      = DISPLAY_NAMES[row["_domain"]]

    picked_a = rng.sample(anchors_pool, min(num_anchors, len(anchors_pool)))
    p_starts, p_lens = sample_prefix_spans(
      spans, d.prefix_window, num_prefixes, rng,
    )
    max_a    = max(picked_a) + k
    max_p    = max((s + l for s, l in zip(p_starts, p_lens)), default=0)
    need_len = max(max_a, max_p)
    sel_dev  = tuple(h[:need_len].to(dev, non_blocking=True) for h in selected)
    ids      = torch.tensor(tokens[:need_len + 1], dtype=torch.long, device=dev)

    anchors = torch.tensor(picked_a, dtype=torch.long, device=dev)
    steps   = anchors[:, None] + torch.arange(k, device=dev)
    a_toks  = ids[anchors]
    t_toks  = ids[steps + 1]

    with gpu_autocast(dev):
      t_logits_a = heads.target_logits(sel_dev[-1][steps])
      t_arg_a    = t_logits_a.argmax(dim=-1)
      ctx_pos    = torch.arange(need_len, device=dev)
      ctx_kvs    = drafter.encode_context(sel_dev, ctx_pos)

      # Mode A: teacher-forced loss + greedy rollout acceptance.
      h_blk = drafter.forward_blocks_train(
        ctx_kvs, need_len, anchors, heads.embed_tokens(a_toks),
      )
      base_logits = heads.lm_head(h_blk)
      prev_tf = torch.cat((a_toks[:, None], t_toks[:, :-1]), dim=1)
      m_tf    = drafter.markov.features(h_blk, heads.embed_tokens(prev_tf))
      d_logits = base_logits + drafter.markov.w2(m_tf)
      conf_tf  = drafter.conf_head(h_blk, m_tf, False)

      picks, m_roll, _ = drafter.rollout_logits(
        h_blk, base_logits, a_toks, heads.embed_tokens, 0.0,
      )
      c_logits = drafter.conf_head.logits(h_blk, m_roll)
      c_probs  = drafter.conf_head(h_blk, m_roll, True)
      acc_mat  = (picks == t_arg_a).float()
      surv_mat = acc_mat.cumprod(dim=1)

      if collect_sts:
        sts_logits.append(c_logits.cpu())
        sts_acc.append(acc_mat.cpu())

      # Per-anchor GDN-aware schedule speedup.
      sched_emit, sched_cost = 0.0, 0.0
      for r in range(len(picked_a)):
        draft_len = sched.schedule(c_probs[r : r + 1], [k])[0]
        if draft_len == 0:
          sched_emit += 1.0
          sched_cost += 1.0
        else:
          got = float(surv_mat[r, :draft_len].sum().item())
          full = got == draft_len
          sched_emit += 1.0 + got
          sched_cost += (
            1.0 + d.verify_cost_ratio * draft_len
            + (0.0 if full else d.replay_cost)
          )

      # Mode B: known-prefix causal + VerifyHead metrics.
      if p_starts:
        p_pos = torch.cat([
          torch.arange(s, s + l, dtype=torch.long, device=dev)
          for s, l in zip(p_starts, p_lens)
        ])
        p_in       = ids[p_pos]
        p_tgt      = ids[p_pos + 1]
        t_logits_p = heads.target_logits(sel_dev[-1][p_pos])
        h_pref     = drafter.forward_train_prefixes(
          ctx_kvs, need_len, p_starts, p_in, p_lens, heads.embed_tokens,
        )
        p_logits = heads.lm_head(h_pref)
        loss_pre = float(
          prefix_distill_loss(p_logits, t_logits_p, p_tgt, params).item(),
        )
        loss_ver = float(
          verify_head_loss(
            drafter, h_pref, t_logits_p, tokens[:need_len + 1], heads, rng,
          ).item(),
        )
        top2    = t_logits_p.topk(2, dim=-1).indices
        pos_tok = top2[:, 0]
        rk2_tok = top2[:, 1]
        n_p     = pos_tok.numel()
        p_hit   = float((p_logits.argmax(dim=-1) == pos_tok).sum().item())
        ctx_neg = []
        for pt in pos_tok.tolist():
          pk = tokens[rng.randrange(need_len + 1)]
          if pk == pt:
            pk = (pt + 1) % params.model.vocab_size
          ctx_neg.append(pk)
        neg_ctx = torch.tensor(ctx_neg, dtype=torch.long, device=dev)
        v_tp  = float((drafter.verify_logits(
          h_pref, pos_tok, heads.embed_tokens, heads.lm_head,
        ) > 0.0).sum().item())
        v_fp2 = float((drafter.verify_logits(
          h_pref, rk2_tok, heads.embed_tokens, heads.lm_head,
        ) > 0.0).sum().item())
        v_fpc = float((drafter.verify_logits(
          h_pref, neg_ctx, heads.embed_tokens, heads.lm_head,
        ) > 0.0).sum().item())
      else:
        loss_pre = loss_ver = p_hit = v_tp = v_fp2 = v_fpc = 0.0
        n_p = 0

    loss_blk = float(
      dspark_loss(d_logits, conf_tf, t_logits_a, t_toks, params).item(),
    )
    tot_loss = (
      loss_blk + d.prefix_weight * loss_pre + d.verify_weight * loss_ver
    )
    for c in (by_dom[dom], overall):
      c["n_rows"]      += 1
      c["n_anchors"]   += len(picked_a)
      c["n_prefix"]    += n_p
      c["total_loss"]  += tot_loss
      c["block_loss"]  += loss_blk
      c["prefix_loss"] += loss_pre
      c["verify_loss"] += loss_ver
      c["full_accept"] += float(surv_mat.sum().item())
      c["sched_emit"]  += sched_emit
      c["sched_cost"]  += sched_cost
      c["prefix_hit"]  += p_hit
      c["v_tp"]        += v_tp
      c["v_fp_rk2"]    += v_fp2
      c["v_fp_ctx"]    += v_fpc
      for j in range(k):
        c[f"acc_{j}"]  += float(acc_mat[:, j].sum().item())
        c[f"surv_{j}"] += float(surv_mat[:, j].sum().item())

  dom_sum = {}
  for dom in DOMAINS:
    name = DISPLAY_NAMES[dom]
    if name in by_dom:
      dom_sum[name] = _summarize_eval(by_dom[name], k)
  dom_sum["Overall"] = _summarize_eval(overall, k)
  out = {"by_domain": dom_sum}
  if measure_latency and dev.type == "cuda":
    out["latency_ms"] = _measure_bf16_latency(drafter, heads)
  if collect_sts and sts_logits:
    out["_sts"] = (torch.cat(sts_logits), torch.cat(sts_acc))
  return out

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--output", type=Path, default=ROOT / "checkpoints/dspark.pt",
  )
  p.add_argument(
    "--report", type=Path, default=ROOT / "results/train_dspark_report.json",
  )
  p.add_argument("--epochs", type=int, default=6)
  p.add_argument("--patience", type=int, default=2)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--anchors", type=int, default=16)
  p.add_argument("--prefixes", type=int, default=4)
  p.add_argument("--workers", type=int, default=6)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--weight-decay", type=float, default=0.01)
  p.add_argument("--limit", type=int)
  p.add_argument("--skip-test", action="store_true")
  args = p.parse_args()

  torch.manual_seed(SEED)
  train0   = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1   = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)
  tst_rows = (
    [] if args.skip_test
    else load_split_rows(args.dataset, "test", limit=args.limit)
  )
  assert train0 and train1, "run scripts/dataset/partition_dataset.py first"

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  heads   = load_frozen_heads(args.model, device="cuda", dtype=torch.bfloat16)
  params  = Params(model=Model(hidden_size=d_model), dspark=DSpark())
  drafter = DSparkModel(params).cuda()
  n_param = sum(x.numel() for x in drafter.parameters())

  shards      = (train0, train1)
  steps_ep    = (
    math.ceil(len(train0) / args.grad_accum)
    + math.ceil(len(train1) / args.grad_accum)
  )
  total_steps = args.epochs * steps_ep
  opt   = torch.optim.AdamW(
    drafter.parameters(), lr=args.lr, weight_decay=args.weight_decay,
  )
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

  d = params.dspark
  report = {
    "config": {
      "seed":          SEED,
      "d_model":       d_model,
      "num_layers":    d.num_layers,
      "num_heads":     d.num_heads,
      "num_kv_heads":  d.num_kv_heads,
      "head_dim":      d.head_dim,
      "block_size":    d.block_size,
      "prefix_window": d.prefix_window,
      "markov_rank":   d.markov_rank,
      "num_params":    n_param,
      "epochs":        args.epochs,
      "patience":      args.patience,
      "grad_accum":    args.grad_accum,
      "anchors":       args.anchors,
      "prefixes":      args.prefixes,
      "lr":            args.lr,
      "weight_decay":  args.weight_decay,
    },
    "train_steps": [],
    "val_epochs":  [],
  }
  _save_report(args.report, report)
  print(
    f"[init] DSpark params={n_param / 1e6:.2f}M steps={total_steps} "
    f"train={len(train0)}+{len(train1)} valid={len(val_rows)} "
    f"test={len(tst_rows)}",
    flush=True,
  )

  step, stale, best, best_ep = 0, 0, math.inf, 0
  t_start = time.perf_counter()

  def flush(batch, epoch, shard_id, rng):
    nonlocal step
    items = [it for it in batch if it is not None]
    if not items:
      return
    opt.zero_grad(set_to_none=True)
    sums = Counter()
    for it in items:
      losses = dual_loss_from_hidden(
        drafter, heads, it["selected"], it["tokens"], it["anchors"],
        it["spans"], rng, args.anchors, args.prefixes,
      )
      (losses["total"] / len(items)).backward()
      for k_name, val in losses.items():
        sums[k_name] += float(val.item())
    torch.nn.utils.clip_grad_norm_(drafter.parameters(), GRAD_CLIP)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    step += 1

    m_tot = sums["total"] / len(items)
    m_blk = sums["block"] / len(items)
    m_pre = sums["prefix"] / len(items)
    m_ver = sums["verify"] / len(items)
    elapsed = time.perf_counter() - t_start
    report["train_steps"].append({
      "step": step, "epoch": epoch + 1, "shard": shard_id,
      "loss": round(m_tot, 6), "block": round(m_blk, 6),
      "prefix": round(m_pre, 6), "verify": round(m_ver, 6),
      "lr": lr, "elapsed_s": round(elapsed, 2),
    })
    if step == 1 or step % 10 == 0 or step == total_steps:
      print(
        f"[ep {epoch + 1}/{args.epochs} s{shard_id}] "
        f"step {step}/{total_steps} loss={m_tot:.4f} "
        f"(blk={m_blk:.4f} pre={m_pre:.4f} ver={m_ver:.4f}) lr={lr:.2e}",
        flush=True,
      )

  for epoch in range(args.epochs):
    ep_t0 = time.perf_counter()
    order = (0, 1) if epoch % 2 == 0 else (1, 0)
    for shard_id in order:
      shard_items, _ = build_cache(
        shards[shard_id], args.model, args.cache, f"train_shard{shard_id}",
        clean_dirs=(f"train_shard{1 - shard_id}", "test"),
      )
      drafter.train()
      rng    = random.Random(SEED + epoch * 2 + shard_id)
      ds     = DSparkDataset(shard_items, d.block_size)
      loader = DataLoader(
        ds, batch_size=None, shuffle=True, num_workers=args.workers,
        prefetch_factor=2 if args.workers else None,
      )
      buf = []
      for item in loader:
        buf.append(item)
        if len(buf) == args.grad_accum:
          flush(buf, epoch, shard_id, rng)
          buf.clear()
      if buf:
        flush(buf, epoch, shard_id, rng)

    val_res  = eval_split(
      _to_bf16_eval(drafter), heads, val_items, args.anchors, args.prefixes,
    )
    overall  = val_res["by_domain"]["Overall"]
    val_loss = overall["loss"]
    ep_sec   = time.perf_counter() - ep_t0
    print(
      f"[epoch {epoch + 1}/{args.epochs}] time={ep_sec:.1f}s "
      f"{_format_eval_row('VAL', overall)}",
      flush=True,
    )
    report["val_epochs"].append({
      "epoch": epoch + 1, "time_s": round(ep_sec, 1), **overall,
    })

    if val_loss < best:
      best, best_ep, stale = val_loss, epoch + 1, 0
      save_checkpoint(drafter, args.output)
    else:
      stale += 1

    report["best_epoch"]    = best_ep
    report["best_val_loss"] = best
    _save_report(args.report, report)

    if stale >= args.patience:
      print(
        f"[early stop] best epoch={best_ep} val_loss={best:.6f}", flush=True,
      )
      break

  assert best_ep > 0, "no checkpoint saved"
  drafter.load_state_dict(
    torch.load(args.output, map_location="cpu", weights_only=True),
  )
  bf16 = _to_bf16_eval(drafter)

  print("--- STS calibration on valid ---", flush=True)
  cal_res = eval_split(
    bf16, heads, val_items, args.anchors, args.prefixes, collect_sts=True,
  )
  sts_logits, sts_acc = cal_res.pop("_sts")
  temps = fit_sts_temperatures(sts_logits.cuda(), sts_acc.cuda())
  drafter.conf_head.temps.copy_(temps.cpu())
  save_checkpoint(drafter, args.output)
  bf16.conf_head.temps.copy_(temps.to(bf16.conf_head.temps.device))
  report["sts_temps"] = [round(x, 4) for x in temps.tolist()]
  print(f"sts_temps={report['sts_temps']}", flush=True)

  val_cal = eval_split(
    bf16, heads, val_items, args.anchors, args.prefixes, measure_latency=True,
  )
  report["valid_calibrated"] = val_cal
  print("=== VALID (calibrated) ===", flush=True)
  for name, s in val_cal["by_domain"].items():
    print(_format_eval_row(name, s), flush=True)
  if "latency_ms" in val_cal:
    print(f"latency_ms={val_cal['latency_ms']}", flush=True)
  _save_report(args.report, report)

  if tst_rows:
    keep = (args.cache / model_cache_key(args.model) / ".keep").exists()
    if keep:
      extractor  = HiddenExtractor(args.model)
      test_items = [(r, extractor) for r in tst_rows]
    else:
      extractor = None
      test_items, _ = build_cache(
        tst_rows, args.model, args.cache, "test",
        clean_dirs=("train_shard0", "train_shard1"),
      )
    test_res = eval_split(
      bf16, heads, test_items, args.anchors, args.prefixes,
      measure_latency=True,
    )
    if extractor is not None:
      del extractor
      torch.cuda.empty_cache()
    print("=== TEST ===", flush=True)
    for name, s in test_res["by_domain"].items():
      print(_format_eval_row(name, s), flush=True)
    report["test"] = test_res
    _save_report(args.report, report)

  clean_cache_dirs(args.cache, args.model, ("train_shard0", "train_shard1"))
  print(f"done! report saved to {args.report}", flush=True)

if __name__ == "__main__":
  main()
