import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from evo_infer import dspark
from evo_infer.mix import MixDraft
from evo_infer.params import Model, Params
from scripts.build_cache import (
  DATASET_DIR, DISPLAY_NAMES, DOMAINS, build_cache, clean_cache_dirs,
  load_split_rows, model_cache_key,
)
from train.dspark.data import (
  DSparkDataset, block_positions, branch_prefix_spans, chunk_prefix_spans,
  prefix_positions, strided_anchors, training_example,
)
from train.dspark.forward import (
  blocks_hidden, load_frozen_heads, prefix_hidden, score_blocks,
)
from train.dspark.loss import mean_losses, mode_a_loss, mode_b_loss
from train.dspark.train import backward_dual_loss, fit_sts_temperatures
from train.utils.common import (
  CACHE_DIR, GRAD_CLIP, SEED, gpu_autocast, load_jsonl, model_device,
  save_checkpoint, save_report,
)
from train.utils.features import HiddenExtractor, load_hidden, prefetch_items

def _to_bf16_eval(drafter):
  bf16 = MixDraft(drafter.params).cuda().bfloat16().eval()
  bf16.load_state_dict(drafter.state_dict())
  return bf16

def _summarize_eval(c, normal_size):
  num_a   = max(1, int(c["num_anchors"]))
  num_p   = int(c["num_prefix"])
  num_b   = int(c["num_branches"])
  total, block, prefix = mean_losses(
    c["block_loss_sum"], c["prefix_loss_sum"], num_a * normal_size, num_p,
  )
  acc     = [round(c[f"acc_{k}"] / num_a, 4) for k in range(normal_size)]
  surv    = [round(c[f"surv_{k}"] / num_a, 4) for k in range(normal_size)]
  return {
    "rows":         int(c["num_rows"]),
    "anchors":      int(c["num_anchors"]),
    "loss":         round(total, 6),
    "block_loss":   round(block, 6),
    "prefix_loss":  round(prefix, 6),
    "mat":          round(1.0 + c["full_accept"] / num_a, 4),
    "sched_mat":    round(c["sched_emit"] / num_a, 4),
    "sched_spd":    round(c["sched_emit"] / max(1e-9, c["sched_cost"]), 4),
    "acc_by_step":  acc,
    "surv_by_step": surv,
    "prefix_acc1":  round(c["prefix_hit"] / max(1, num_p), 4),
    "branch_acc":   round(c["br_win"] / max(1, num_b), 4),
    "branch_fpr":   round(c["br_fp"] / max(1, num_b), 4),
  }

def _format_eval_row(name, s):
  return (
    f"{name:<18} loss={s['loss']:.4f} (blk={s['block_loss']:.4f} "
    f"pre={s['prefix_loss']:.4f}) "
    f"mat={s['mat']:.2f} spd={s['sched_spd']:.2f}x "
    f"acc1={s['acc_by_step'][0]:.3f} pre1={s['prefix_acc1']:.3f} "
    f"brAcc={s['branch_acc']:.3f} brFPR={s['branch_fpr']:.3f}"
  )

@torch.no_grad()
def _measure_bf16_latency(drafter, heads):
  dev  = model_device(drafter)
  cfg  = drafter.params.dspark
  ctx  = 2048
  bs   = drafter.params.cache.block_size
  pgs  = (ctx + bs - 1) // bs
  kv   = dspark.KVCache(pgs, drafter)
  tbl  = list(range(pgs))
  pref = torch.ones(cfg.mix_size + 1, dtype=torch.long, device=dev)
  for _ in range(5):
    drafter.draft(
      kv, [tbl], [ctx], [1], heads.embed_tokens, heads.lm_head, 0.0,
    )
    drafter.verify_prefix(
      kv, tbl, ctx, pref, heads.embed_tokens, heads.lm_head,
    )
  torch.cuda.synchronize()
  d_ms, p_ms = [], []
  for _ in range(30):
    t0 = time.perf_counter()
    drafter.draft(
      kv, [tbl], [ctx], [1], heads.embed_tokens, heads.lm_head, 0.0,
    )
    torch.cuda.synchronize()
    d_ms.append((time.perf_counter() - t0) * 1000.0)
    t0 = time.perf_counter()
    drafter.verify_prefix(
      kv, tbl, ctx, pref, heads.embed_tokens, heads.lm_head,
    )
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
  drafter, heads, items, stride, chunk_anchors, chunk_prefix_tokens,
  collect_sts=False, measure_latency=False,
):
  drafter.eval()
  params   = drafter.params
  s        = params.spec
  d        = params.dspark
  k        = d.normal_size
  max_seqs = params.scheduler.max_seqs
  dev      = model_device(drafter)
  sched    = dspark.Scheduler(params)
  rng      = random.Random(SEED)

  by_dom, overall = defaultdict(Counter), Counter()
  sts_logits, sts_acc = [], []

  for row, source in prefetch_items(items):
    ex = training_example(row, k)
    if ex is None:
      continue
    tokens, anchors_pool, copy_segs = ex
    selected = load_hidden(source, tokens[:-1])
    dom      = DISPLAY_NAMES[row["_domain"]]

    picked_a = strided_anchors(anchors_pool, stride, 0)
    p_starts, p_lens, p_wrongs = branch_prefix_spans(
      tokens, copy_segs, s.min_copy, d.mix_size, rng,
    )
    total_a  = len(picked_a)
    max_a    = max(picked_a) + k
    max_p    = max((st + ln for st, ln in zip(p_starts, p_lens)), default=0)
    need_len = max(max_a, max_p)
    sel_dev  = tuple(h[:need_len].to(dev, non_blocking=True) for h in selected)
    ids      = torch.tensor(tokens[:need_len + 1], dtype=torch.long, device=dev)

    with gpu_autocast(dev):
      ctx_pos = torch.arange(need_len, device=dev)
      ctx_kvs = drafter.encode(sel_dev, ctx_pos)

      # Mode A: chunked strided teacher-forced loss + greedy rollout acceptance.
      blk_loss_sum = full_acc = sched_emit = sched_cost = 0.0
      acc_sum      = [0.0] * k
      surv_sum     = [0.0] * k
      for i in range(0, total_a, chunk_anchors):
        chunk_a     = picked_a[i : i + chunk_anchors]
        anchors, steps = block_positions(chunk_a, k, dev)
        a_toks      = ids[anchors]
        t_toks      = ids[steps + 1]
        t_logits_a  = heads.target_logits(sel_dev[-1][steps])
        t_arg_a     = t_logits_a.argmax(dim=-1)
        h_blk       = blocks_hidden(
          drafter, ctx_kvs, anchors, a_toks, heads.embed_tokens,
        )
        base_logits = heads.lm_head(h_blk)
        d_logits, conf_tf = score_blocks(
          drafter, h_blk, a_toks, t_toks, heads.embed_tokens, base_logits,
        )
        with torch.autocast(dev.type, enabled=False):
          loss_c = float(
            mode_a_loss(d_logits, t_logits_a, conf_tf).item(),
          )
        blk_loss_sum += loss_c * len(chunk_a) * k

        picks, m_roll, _ = drafter.rollout(
          h_blk, base_logits, a_toks, heads.embed_tokens, 0.0,
        )
        c_probs  = drafter.conf_head(h_blk, m_roll)
        acc_mat  = (picks == t_arg_a).float()
        surv_mat = acc_mat.cumprod(dim=1)
        full_acc += float(surv_mat.sum().item())
        for j in range(k):
          acc_sum[j]  += float(acc_mat[:, j].sum().item())
          surv_sum[j] += float(surv_mat[:, j].sum().item())

        if collect_sts:
          sts_logits.append(drafter.conf_head.logits(h_blk, m_roll).cpu())
          sts_acc.append(acc_mat.cpu())

        # Batch GDN-aware schedule speedup in realistic max_seqs-sized batches.
        for b0 in range(0, len(chunk_a), max_seqs):
          sub_p = c_probs[b0 : b0 + max_seqs]
          sub_s = surv_mat[b0 : b0 + max_seqs]
          bs    = sub_p.size(0)
          d_lens     = sched.schedule(sub_p, [k] * bs)
          num_failed = 0
          sched_emit += float(bs)
          for r, dl in enumerate(d_lens):
            if dl > 0:
              got = float(sub_s[r, :dl].sum().item())
              sched_emit += got
              if got < dl:
                num_failed += 1
          step_cost   = (
            1.0 + s.verify_cost * sum(d_lens) + s.undo_cost * num_failed
          )
          sched_cost += bs * step_cost

      # Mode B: known-prefix causal + lm_head branch/overshoot metrics.
      num_p = sum(p_lens)
      num_b = len(p_starts)
      pre_loss_sum = p_hit = br_win = br_fp = 0.0
      for cs, cl, cw in chunk_prefix_spans(
        p_starts, p_lens, p_wrongs, chunk_prefix_tokens,
      ):
        c_tok = sum(cl)
        p_pos, div_idx, wrong_t = prefix_positions(cs, cl, cw, dev)
        p_in       = ids[p_pos]
        p_tgt      = ids[p_pos + 1]
        t_logits_p = heads.target_logits(sel_dev[-1][p_pos])
        h_pref     = prefix_hidden(
          drafter, ctx_kvs, cs, p_in, cl, heads.embed_tokens,
        )
        p_logits   = heads.lm_head(h_pref)
        loss_p     = mode_b_loss(p_logits, t_logits_p)
        end_logits = p_logits[div_idx].float()
        end_probs  = end_logits.softmax(dim=-1)
        pos_l      = end_logits.gather(-1, p_tgt[div_idx, None]).squeeze(-1)
        neg_l      = end_logits.gather(-1, wrong_t[:, None]).squeeze(-1)
        neg_p      = end_probs.gather(-1, wrong_t[:, None]).squeeze(-1)
        pre_loss_sum += loss_p.item() * c_tok
        p_hit        += float((p_logits.argmax(dim=-1) == p_tgt).sum().item())
        br_win       += float((pos_l > neg_l).sum().item())
        br_fp        += float((neg_p >= 0.5).sum().item())

    for c in (by_dom[dom], overall):
      c["num_rows"]        += 1
      c["num_anchors"]     += total_a
      c["num_prefix"]      += num_p
      c["num_branches"]    += num_b
      c["block_loss_sum"]  += blk_loss_sum
      c["prefix_loss_sum"] += pre_loss_sum
      c["full_accept"]     += full_acc
      c["sched_emit"]      += sched_emit
      c["sched_cost"]      += sched_cost
      c["prefix_hit"]      += p_hit
      c["br_win"]          += br_win
      c["br_fp"]           += br_fp
      for j in range(k):
        c[f"acc_{j}"]  += acc_sum[j]
        c[f"surv_{j}"] += surv_sum[j]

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

def _iter_focus_slices(
  base_focus, base_replay, extra_rows, replay_ratio,
  extra_slice, model, extra_cache, rng,
):
  n_focus  = len(base_focus) + len(extra_rows)
  n_replay = (
    len(base_replay) if replay_ratio is None
    else min(len(base_replay), round(n_focus * replay_ratio))
  )
  replay   = rng.sample(base_replay, n_replay) if n_replay else []
  cached   = list(base_focus) + replay
  rng.shuffle(cached)
  if not extra_rows:
    yield "mix", cached
    return

  assert extra_cache is not None and extra_slice > 0
  extra = list(extra_rows)
  rng.shuffle(extra)
  num_slices = math.ceil(len(extra) / extra_slice)
  try:
    for si in range(num_slices):
      ex_chunk = extra[si * extra_slice : (si + 1) * extra_slice]
      c_lo     = si * len(cached) // num_slices
      c_hi     = (si + 1) * len(cached) // num_slices
      if extra_cache.exists():
        shutil.rmtree(extra_cache)
      extra_cache.mkdir(parents=True, exist_ok=True)
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
      ex_items, _ = build_cache(ex_chunk, model, extra_cache, "slice")
      yield f"x{si}", ex_items + cached[c_lo:c_hi]
      shutil.rmtree(extra_cache, ignore_errors=True)
  finally:
    shutil.rmtree(extra_cache, ignore_errors=True)

def _lr_factor(step, total_steps, warmup_steps):
  if warmup_steps > 0 and step < warmup_steps:
    return (step + 1) / warmup_steps
  prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
  return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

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
  p.add_argument("--init", type=Path)
  p.add_argument("--extra-dataset", type=Path)
  p.add_argument("--extra-cache", type=Path)
  p.add_argument("--extra-slice", type=int, default=200)
  p.add_argument("--focus-domains", type=str)
  p.add_argument("--replay-ratio", type=float)
  p.add_argument("--warmup-ratio", type=float, default=0.0)
  p.add_argument("--epochs", type=int, default=6)
  p.add_argument("--patience", type=int, default=2)
  p.add_argument("--grad-accum", type=int, default=8)
  p.add_argument("--stride", type=int, default=4)
  p.add_argument("--chunk-anchors", type=int, default=128)
  p.add_argument("--chunk-prefix-tokens", type=int, default=1024)
  p.add_argument("--workers", type=int, default=6)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--weight-decay", type=float, default=0.01)
  p.add_argument("--limit", type=int)
  p.add_argument("--skip-test", action="store_true")
  p.add_argument("--resume", action="store_true")
  args = p.parse_args()
  assert not (args.resume and args.init), "--resume and --init are exclusive"
  assert 0.0 <= args.warmup_ratio < 1.0
  assert args.replay_ratio is None or args.replay_ratio >= 0.0

  torch.manual_seed(SEED)
  train0   = load_split_rows(args.dataset, "train", shard=0, limit=args.limit)
  train1   = load_split_rows(args.dataset, "train", shard=1, limit=args.limit)
  val_rows = load_split_rows(args.dataset, "valid", limit=args.limit)
  tst_rows = (
    [] if args.skip_test
    else load_split_rows(args.dataset, "test", limit=args.limit)
  )
  assert train0 and train1, "run scripts/dataset/partition_dataset.py first"

  focus_domains = (
    [x.strip() for x in args.focus_domains.split(",") if x.strip()]
    if args.focus_domains else []
  )
  assert all(x in DOMAINS for x in focus_domains), f"bad {focus_domains}"
  extra_rows = []
  if args.extra_dataset is not None:
    extra_rows = load_jsonl(args.extra_dataset)
    if args.limit is not None:
      extra_rows = extra_rows[:args.limit]
    for r in extra_rows:
      r.setdefault("_domain", r.get("domain", "chat_extra"))
    assert args.extra_cache is not None, "--extra-cache required"
  focus_mode = bool(focus_domains or extra_rows)

  val_items, d_model = build_cache(val_rows, args.model, args.cache, "valid")
  heads   = load_frozen_heads(args.model, device="cuda", dtype=torch.bfloat16)
  params     = Params(model=Model(hidden_size=d_model))
  drafter    = MixDraft(params).cuda()
  num_params = sum(x.numel() for x in drafter.parameters())
  if args.init is not None:
    drafter.load_state_dict(
      torch.load(args.init, map_location="cpu", weights_only=True),
    )
    drafter.conf_head.temps.fill_(1.0)

  shards = (train0, train1)
  base_focus, base_replay = [], []
  if focus_mode:
    focus_set = set(focus_domains)
    all_base  = (
      build_cache(train0, args.model, args.cache, "train_shard0")[0]
      + build_cache(train1, args.model, args.cache, "train_shard1")[0]
    )
    for pair in all_base:
      if pair[0]["_domain"] in focus_set:
        base_focus.append(pair)
      else:
        base_replay.append(pair)
    n_focus  = len(base_focus) + len(extra_rows)
    n_replay = (
      len(base_replay) if args.replay_ratio is None
      else min(len(base_replay), round(n_focus * args.replay_ratio))
    )
    assert n_focus + n_replay > 0
    steps_ep = math.ceil((n_focus + n_replay) / args.grad_accum)
  else:
    steps_ep = (
      math.ceil(len(train0) / args.grad_accum)
      + math.ceil(len(train1) / args.grad_accum)
    )
  total_steps  = args.epochs * steps_ep
  warmup_steps = int(round(total_steps * args.warmup_ratio))
  opt   = torch.optim.AdamW(
    drafter.parameters(), lr=args.lr, weight_decay=args.weight_decay,
  )

  d = params.dspark
  report = {
    "config": {
      "seed":          SEED,
      "d_model":       d_model,
      "num_layers":    d.num_layers,
      "num_heads":     d.num_heads,
      "num_kv_heads":  d.num_kv_heads,
      "head_dim":      d.head_dim,
      "normal_size":   d.normal_size,
      "mix_size":      d.mix_size,
      "markov_rank":   d.markov_rank,
      "num_params":    num_params,
      "epochs":        args.epochs,
      "patience":      args.patience,
      "grad_accum":    args.grad_accum,
      "stride":              args.stride,
      "chunk_anchors":       args.chunk_anchors,
      "chunk_prefix_tokens": args.chunk_prefix_tokens,
      "lr":                  args.lr,
      "warmup_ratio":        args.warmup_ratio,
      "weight_decay":  args.weight_decay,
      "init":          str(args.init) if args.init else None,
      "extra_dataset": str(args.extra_dataset) if args.extra_dataset else None,
      "extra_rows":    len(extra_rows),
      "extra_slice":   args.extra_slice if extra_rows else None,
      "focus_domains": focus_domains or None,
      "replay_ratio":  args.replay_ratio,
    },
    "train_steps": [],
    "val_epochs":  [],
  }
  start_ep, step, stale, best, best_ep, t_offset = 0, 0, 0, math.inf, 0, 0.0
  if args.resume:
    prev     = json.loads(args.report.read_text(encoding="utf-8"))
    start_ep = len(prev["val_epochs"])
    assert start_ep > 0 and prev["best_epoch"] == start_ep
    drafter.load_state_dict(
      torch.load(args.output, map_location="cpu", weights_only=True),
    )
    report["train_steps"] = [
      s for s in prev["train_steps"] if s["epoch"] <= start_ep
    ]
    report["val_epochs"]    = prev["val_epochs"]
    report["best_epoch"]    = best_ep = prev["best_epoch"]
    report["best_val_loss"] = best    = prev["best_val_loss"]
    step     = report["train_steps"][-1]["step"]
    t_offset = report["train_steps"][-1]["elapsed_s"]
    for pg in opt.param_groups:
      pg["initial_lr"] = args.lr

  sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: _lr_factor(s, total_steps, warmup_steps),
    last_epoch=step - 1,
  )
  save_report(args.report, report)
  extra_info = f" extra={len(extra_rows)}" if extra_rows else ""
  print(
    f"[init] DSpark params={num_params / 1e6:.2f}M steps={total_steps} "
    f"warmup={warmup_steps} train={len(train0)}+{len(train1)}{extra_info} "
    f"valid={len(val_rows)} test={len(tst_rows)} "
    f"start_ep={start_ep} step={step}",
    flush=True,
  )

  t_start = time.perf_counter()

  def flush(batch, epoch, shard_id, offset, rng):
    nonlocal step
    items = [it for it in batch if it is not None]
    if not items:
      return
    opt.zero_grad(set_to_none=True)
    res = backward_dual_loss(
      drafter, heads, items, rng, args.stride, offset,
      args.chunk_anchors, args.chunk_prefix_tokens,
    )
    torch.nn.utils.clip_grad_norm_(drafter.parameters(), GRAD_CLIP)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    step += 1

    m_tot = res["total"]
    m_blk = res["block"]
    m_pre = res["prefix"]
    n_anc = int(res["num_anchors"])
    n_pre = int(res["num_prefix"])
    elapsed = t_offset + (time.perf_counter() - t_start)
    report["train_steps"].append({
      "step": step, "epoch": epoch + 1, "shard": shard_id, "offset": offset,
      "anchors": n_anc, "prefix_tokens": n_pre, "loss": round(m_tot, 6),
      "block": round(m_blk, 6), "prefix": round(m_pre, 6),
      "lr": lr, "elapsed_s": round(elapsed, 2),
    })
    if step == 1 or step % 10 == 0 or step == total_steps:
      print(
        f"[ep {epoch + 1}/{args.epochs} {shard_id} off={offset}] "
        f"step {step}/{total_steps} anc={n_anc} pre={n_pre} "
        f"loss={m_tot:.4f} (blk={m_blk:.4f} pre={m_pre:.4f}) lr={lr:.2e}",
        flush=True,
      )

  ep_rng      = random.Random(SEED)
  offset_pool = []
  for _ in range(start_ep):
    ep_rng.randrange(args.stride)
  for epoch in range(start_ep, args.epochs):
    ep_t0 = time.perf_counter()
    if focus_mode or args.init is not None:
      if not offset_pool:
        offset_pool = list(range(args.stride))
        ep_rng.shuffle(offset_pool)
      offset = offset_pool.pop()
    else:
      offset = ep_rng.randrange(args.stride)

    if focus_mode:
      rng = random.Random(SEED + epoch)
      buf = []
      slices = _iter_focus_slices(
        base_focus, base_replay, extra_rows, args.replay_ratio,
        args.extra_slice, args.model, args.extra_cache, ep_rng,
      )
      for tag, slice_items in slices:
        drafter.train()
        ds     = DSparkDataset(slice_items, d.normal_size)
        loader = DataLoader(
          ds, batch_size=None, shuffle=True, num_workers=args.workers,
          prefetch_factor=2 if args.workers else None,
        )
        for item in loader:
          buf.append(item)
          if len(buf) == args.grad_accum:
            flush(buf, epoch, tag, offset, rng)
            buf.clear()
      if buf:
        flush(buf, epoch, "end", offset, rng)
    else:
      order = (0, 1) if epoch % 2 == 0 else (1, 0)
      for shard_id in order:
        shard_items, _ = build_cache(
          shards[shard_id], args.model, args.cache, f"train_shard{shard_id}",
          clean_dirs=(f"train_shard{1 - shard_id}", "test"),
        )
        drafter.train()
        rng    = random.Random(SEED + epoch * 2 + shard_id)
        ds     = DSparkDataset(shard_items, d.normal_size)
        loader = DataLoader(
          ds, batch_size=None, shuffle=True, num_workers=args.workers,
          prefetch_factor=2 if args.workers else None,
        )
        buf = []
        for item in loader:
          buf.append(item)
          if len(buf) == args.grad_accum:
            flush(buf, epoch, f"s{shard_id}", offset, rng)
            buf.clear()
        if buf:
          flush(buf, epoch, f"s{shard_id}", offset, rng)

    val_res  = eval_split(
      _to_bf16_eval(drafter), heads, val_items, args.stride,
      args.chunk_anchors, args.chunk_prefix_tokens,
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
    save_report(args.report, report)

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
    bf16, heads, val_items, args.stride, args.chunk_anchors,
    args.chunk_prefix_tokens, collect_sts=True,
  )
  sts_logits, sts_acc = cal_res.pop("_sts")
  temps = fit_sts_temperatures(sts_logits.cuda(), sts_acc.cuda())
  drafter.conf_head.temps.copy_(temps.cpu())
  save_checkpoint(drafter, args.output)
  bf16.conf_head.temps.copy_(temps.to(bf16.conf_head.temps.device))
  report["sts_temps"] = [round(x, 4) for x in temps.tolist()]
  print(f"sts_temps={report['sts_temps']}", flush=True)

  val_cal = eval_split(
    bf16, heads, val_items, args.stride, args.chunk_anchors,
    args.chunk_prefix_tokens, measure_latency=True,
  )
  report["valid_calibrated"] = val_cal
  print("=== VALID (calibrated) ===", flush=True)
  for name, s in val_cal["by_domain"].items():
    print(_format_eval_row(name, s), flush=True)
  if "latency_ms" in val_cal:
    print(f"latency_ms={val_cal['latency_ms']}", flush=True)
  save_report(args.report, report)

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
      bf16, heads, test_items, args.stride, args.chunk_anchors,
      args.chunk_prefix_tokens, measure_latency=True,
    )
    if extractor is not None:
      del extractor
      torch.cuda.empty_cache()
    print("=== TEST ===", flush=True)
    for name, s in test_res["by_domain"].items():
      print(_format_eval_row(name, s), flush=True)
    report["test"] = test_res
    save_report(args.report, report)

  clean_cache_dirs(args.cache, args.model, ("train_shard0", "train_shard1"))
  print(f"done! report saved to {args.report}", flush=True)

if __name__ == "__main__":
  main()
