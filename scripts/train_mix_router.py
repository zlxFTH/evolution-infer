import argparse
from collections import defaultdict
import copy
from dataclasses import replace
import gc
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
import torch.nn.functional as F

from evo_infer.dspark import model as ds_model
from evo_infer.dspark import scheduler as ds_scheduler
from evo_infer.l_locator import LLocator
from evo_infer.mix.router import (
  CopyConfHead, FEATURE_DIM, build_candidate_features, common_prefix_len,
)
from evo_infer.params import Params
from evo_infer.r_locator import RLocator
from evo_infer.r_locator.gdn import _gdn_forward_batch, _score_wave_hits
from evo_infer.utils.gdn import CONV_WIDTH
from scripts.build_cache import (
  DATASET_DIR, DOMAINS, load_split_rows, model_cache_key,
)
from train.dspark.forward import (
  blocks_hidden, encode_ctx_kvs, load_frozen_heads,
)
from train.utils.common import CACHE_DIR, SEED
from train.utils.data import token_ids
from train.utils.features import prefetch_items

def _load_mod(mod, ckpt_path, dev, dtype):
  state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
  mod.load_state_dict(state)
  mod = mod.to(device=dev, dtype=dtype).eval().requires_grad_(False)
  if hasattr(mod, "prepare"):
    mod.prepare()
  return mod

def _cached_items(
  dataset_dir, cache_dir, model_dir, split, max_per_dom, min_gen_len,
):
  import hashlib
  from array import array

  key = model_cache_key(model_dir)
  items_by_dom = defaultdict(list)
  if split == "train":
    shards = ((0, "train_shard0"), (1, "train_shard1"))
  else:
    shards = ((None, split),)

  for shard, subdir in shards:
    rows = load_split_rows(dataset_dir, split, shard=shard)
    root = cache_dir / key / subdir
    for row in rows:
      ids = token_ids(row)[:-1]
      if len(ids) <= len(row["prompt_ids"]) + min_gen_len:
        continue
      h = hashlib.sha256(array("I", ids).tobytes()).hexdigest() + ".pt"
      p = root / h
      if p.is_file():
        items_by_dom[row["_domain"]].append((row, p))

  rng = random.Random(SEED)
  out = []
  for dom in DOMAINS:
    pool = items_by_dom.get(dom, [])
    if max_per_dom is not None and max_per_dom > 0 and len(pool) > max_per_dom:
      pool = rng.sample(pool, max_per_dom)
    out.extend(pool)
  return out

def _sample_anchors(prompt_len, n_tok, min_copy, max_anchors):
  lo = max(prompt_len, min_copy)
  hi = n_tok - 1
  if lo > hi:
    return []
  if max_anchors <= 0:
    return list(range(lo, hi + 1))
  step = max(1, (hi - lo + 1) // max_anchors)
  return list(range(lo, hi + 1, step))[:max_anchors]

@torch.inference_mode()
def _dspark_rollout(dspark, ctx_kvs, anchors, ids, embed_tok, lm_head, dev):
  starts = torch.tensor(anchors, dtype=torch.long, device=dev)
  last_tok = torch.tensor(
    [ids[t] for t in anchors], dtype=torch.long, device=dev,
  )
  h = blocks_hidden(dspark, ctx_kvs, starts, last_tok, embed_tok)
  base_logits = lm_head(h)
  gates = dspark.markov.gate(h).sigmoid()
  prev = last_tok
  tokens, m_steps = [], []
  for k in range(dspark.normal_size):
    m_k = gates[:, k] * dspark.markov.in_proj(embed_tok(prev))
    bias = dspark.markov.w2(m_k)
    prev = base_logits[:, k].add_(bias).argmax(dim=-1)
    tokens.append(prev)
    m_steps.append(m_k)
  tok_t = torch.stack(tokens, dim=1)
  m_t = torch.stack(m_steps, dim=1)
  step_conf = dspark.conf_head(h, m_t).float()
  pre_probs = step_conf.cumprod(dim=1)
  max_l = base_logits.max(dim=-1).values.float()
  lse = base_logits.float().logsumexp(dim=-1)
  return tok_t.tolist(), step_conf.tolist(), pre_probs.tolist(), (
    base_logits, lse, max_l,
  )

@torch.inference_mode()
def _batch_locate_row(
  l_loc, l_k, l_v, l_q, anchors, ids, prompt_len, min_copy, top_k,
):
  pos_map = defaultdict(list)
  for p in range(prompt_len):
    pos_map[ids[p]].append(p)
  prev_t, prev_ov, prev_ai_t = prompt_len, {}, None
  th = l_loc.params.l_locator.start_threshold
  thresh = math.log(th / (1.0 - th))
  dev = l_k.device
  trig = []
  pos_l, ov_l, t_l, q_l, meta_l = [], [], [], [], []

  def _flush():
    if not pos_l:
      return
    pos_t = torch.tensor(pos_l, dtype=torch.long, device=dev)
    ov_t = torch.tensor(ov_l, dtype=torch.long, device=dev)
    t_t = torch.tensor(t_l, dtype=torch.long, device=dev)
    qi_t = torch.tensor(q_l, dtype=torch.long, device=dev)
    scores = []
    for c0 in range(0, len(pos_l), 8192):
      c1 = min(len(pos_l), c0 + 8192)
      sc = l_loc.forward_scores(
        l_k, l_v, pos_t[c0:c1], ov_t[c0:c1], t_t[c0:c1], l_q[qi_t[c0:c1]],
      )
      scores.extend(sc.tolist())
    for t_a, cands_pos, a, b in meta_l:
      sub = scores[a:b]
      if max(sub) > thresh:
        ranked = sorted(
          zip(cands_pos, sub), key=lambda item: item[1], reverse=True,
        )
        trig.append((t_a, ranked[:top_k]))
    pos_l.clear()
    ov_l.clear()
    t_l.clear()
    q_l.clear()
    meta_l.clear()

  for ai, t in enumerate(anchors):
    if t > prev_t:
      for p in range(prev_t, t):
        pos_map[ids[p]].append(p)
      prev_t = t
    tok, prev_tok = ids[t], ids[t - 1]
    plist = pos_map.get(tok, ())
    lim_p = t - min_copy
    is_contig = prev_ai_t == t - 1
    cur_ov, cands_pos, cands_ov = {}, [], []
    for p in plist:
      if p > lim_p:
        break
      if p == 0 or ids[p - 1] != prev_tok:
        ov = 0
      elif is_contig:
        ov = prev_ov.get(p - 1, 0) + 1
      else:
        ov = 1
        while ov < p and ids[p - 1 - ov] == ids[t - 1 - ov]:
          ov += 1
      cur_ov[p] = ov
      cands_pos.append(p)
      cands_ov.append(ov)
    prev_ov, prev_ai_t = cur_ov, t
    if cands_pos:
      off = len(pos_l)
      n = len(cands_pos)
      meta_l.append((t, cands_pos, off, off + n))
      pos_l.extend(cands_pos)
      ov_l.extend(cands_ov)
      t_l.extend([t] * n)
      q_l.extend([ai] * n)
      if len(pos_l) >= 8192:
        _flush()
  _flush()
  return trig

@torch.inference_mode()
def _batch_r_locate(r_loc, r_x, r_q, reqs, min_copy):
  n_req = len(reqs)
  if not n_req:
    return [], [], []
  cfg = r_loc.params.r_locator
  thresh = math.log(cfg.stop_threshold / (1.0 - cfg.stop_threshold))
  results = [l_pos for _, l_pos, _ in reqs]
  cur_max = [float("-inf")] * n_req
  cur_sum = [0.0] * n_req
  cur_cnt = [0] * n_req
  r_max_out = [0.0] * n_req
  r_mean_out = [0.0] * n_req
  active = []
  for req_i, (row_i, l_pos, lim) in enumerate(reqs):
    if lim - l_pos >= min_copy:
      active.append((req_i, row_i, l_pos, lim, len(active)))
  if not active:
    return results, r_max_out, r_mean_out

  n_act = len(active)
  nh, hd = r_loc.gdn.num_heads, r_loc.gdn.head_dim
  d = r_x.size(-1)
  conv_buf = r_x.new_zeros((n_act, CONV_WIDTH, 3 * d))
  recur_buf = r_x.new_zeros((n_act, nh, hd, hd), dtype=torch.float32)

  offset = 0
  while active:
    chunks, lens, sids, sc_meta = [], [], [], []
    for req_i, row_i, l_pos, lim, sid in active:
      s0 = l_pos + offset
      s1 = min(lim, s0 + cfg.scan_chunk)
      ch = r_x[s0:s1]
      if offset == 0:
        ch = torch.cat((r_q[row_i : row_i + 1], ch), dim=0)
      chunks.append(ch)
      lens.append(ch.size(0))
      sids.append(sid)
      sc_meta.append((req_i, row_i, l_pos, lim, sid, s1, ch.size(0)))

    feat = _gdn_forward_batch(
      r_loc.gdn, torch.cat(chunks, dim=0), lens, sids, conv_buf, recur_buf,
    )
    sc_f, sc_q, spans = [], [], []
    off, sc_off = 0, 0
    skip = max(0, min_copy - offset)
    q_pad = 1 if offset == 0 else 0
    for req_i, row_i, l_pos, lim, sid, s1, clen in sc_meta:
      f_len = clen - q_pad
      if skip < f_len:
        n_sc = f_len - skip
        sc_f.append(feat[off + q_pad + skip : off + clen])
        sc_q.append(r_q[row_i : row_i + 1].expand(n_sc, -1))
        spans.append((sc_off, sc_off + n_sc))
        sc_off += n_sc
      else:
        spans.append((0, 0))
      off += clen

    if sc_f:
      scores = r_loc._score(torch.cat(sc_f, dim=0), torch.cat(sc_q, dim=0))
      first, stats = _score_wave_hits(
        scores, spans, len(sc_meta), thresh, return_stats=True,
      )
    else:
      first = [-1] * len(sc_meta)
      stats = None

    next_active = []
    for idx, ((req_i, row_i, l_pos, lim, sid, s1, _), pos) in enumerate(
      zip(sc_meta, first),
    ):
      if stats is not None:
        _, w_cnt, w_sum, w_max, stop_val = stats[idx]
        if w_cnt > 0:
          if w_max > cur_max[req_i]:
            cur_max[req_i] = w_max
          cur_sum[req_i] += w_sum
          cur_cnt[req_i] += int(w_cnt)
      if pos >= 0:
        results[req_i] = l_pos + offset + skip + pos
        if cur_cnt[req_i] > 0:
          r_max_out[req_i] = cur_max[req_i]
          r_mean_out[req_i] = cur_sum[req_i] / cur_cnt[req_i]
        else:
          sv = stats[idx][4]
          r_max_out[req_i] = sv
          r_mean_out[req_i] = sv
        continue
      if s1 >= lim:
        results[req_i] = lim
        if cur_cnt[req_i] > 0:
          r_max_out[req_i] = cur_max[req_i]
          r_mean_out[req_i] = cur_sum[req_i] / cur_cnt[req_i]
      else:
        next_active.append((req_i, row_i, l_pos, lim, sid))
    active = next_active
    offset += cfg.scan_chunk
  return results, r_max_out, r_mean_out

@torch.inference_mode()
def _extract_split(
  items, l_loc, r_loc, dspark, embed_tok, lm_head, params, max_anchors,
):
  dev = params.runtime.device
  min_copy = params.spec.min_copy
  top_k = params.mix.top_k
  ds_n = params.dspark.normal_size
  sched = ds_scheduler.Scheduler(params)
  cand_feats, cand_rlens, cand_lcps, cand_pre_lcps = [], [], [], []
  cand_acc, cand_aid = [], []
  anchor_meta = []

  t0 = time.perf_counter()
  for idx, (row, hidden) in enumerate(prefetch_items(items), start=1):
    ids = token_ids(row)
    prompt_len = len(row["prompt_ids"])
    n_tok = len(ids) - 1
    anchors = _sample_anchors(prompt_len, n_tok, min_copy, max_anchors)
    if not anchors:
      continue

    h_dev = tuple(h[:n_tok].to(dev, non_blocking=True) for h in hidden)
    l_x = l_loc.encode_src(h_dev)
    l_k, l_v = l_loc.project_kv(l_x, 0)
    a_t = torch.tensor(anchors, dtype=torch.long, device=dev)
    l_q = l_loc.encode_query([h[a_t - 1] for h in h_dev])

    trig = _batch_locate_row(
      l_loc, l_k, l_v, l_q, anchors, ids, prompt_len, min_copy, top_k=top_k,
    )
    if not trig:
      continue

    r_x = r_loc.encode_src(h_dev)
    ctx_pos = torch.arange(n_tok, dtype=torch.long, device=dev)
    ctx_kvs = encode_ctx_kvs(dspark, h_dev, ctx_pos)

    for c0 in range(0, len(trig), 32):
      sub_trig = trig[c0 : c0 + 32]
      trig_ts = [t for t, _ in sub_trig]
      r_t = torch.tensor(trig_ts, dtype=torch.long, device=dev)
      r_q = r_loc.encode_query([h[r_t - 1] for h in h_dev])
      drafts, step_conf, pre_probs, (logits, lse, max_l) = _dspark_rollout(
        dspark, ctx_kvs, trig_ts, ids, embed_tok, lm_head, dev,
      )
      ds_lens = sched.schedule(pre_probs, [ds_n] * len(trig_ts))

      cand_rows, r_reqs, r_meta = [], [], []
      for row_i, (t, top) in enumerate(sub_trig):
        aid = len(anchor_meta)
        target = ids[t + 1 :]
        ds_len = ds_lens[row_i]
        acc_ds = common_prefix_len(drafts[row_i][:ds_len], target)
        e_ds = float(sum(pre_probs[row_i]))
        anchor_meta.append((
          row["_domain"], ds_len, acc_ds, e_ds,
          top[0][1] if top else -99.0,
        ))
        if not top:
          continue
        top1_sc = top[0][1]
        max_len = len(target) - 1
        if max_len + 1 < min_copy:
          continue
        for l_pos, l_sc in top:
          if t - l_pos < min_copy:
            continue
          lim = min(t, l_pos + 1 + max_len)
          r_reqs.append((row_i, l_pos, lim))
          r_meta.append((aid, row_i, l_pos, l_sc, top1_sc, target))

      r_ends, r_maxs_in, r_means_in = _batch_r_locate(
        r_loc, r_x, r_q, r_reqs, min_copy,
      )
      for (
        (_, l_pos, _), r, r_mx, r_mn, (aid, row_i, _, l_sc, top1_sc, target),
      ) in zip(r_reqs, r_ends, r_maxs_in, r_means_in, r_meta):
        if r - l_pos >= min_copy:
          extra = ids[l_pos + 1 : r]
          if extra:
            cand_rows.append((row_i, l_sc, top1_sc, extra, r_mx, r_mn))
            cand_acc.append(float(common_prefix_len(extra, target)))
            cand_aid.append((aid, l_sc))

      if cand_rows:
        feat, r_len, lcp, pre_lcp = build_candidate_features(
          cand_rows, drafts, step_conf, pre_probs, logits, lse, max_l,
        )
        cand_feats.append(feat.cpu())
        cand_rlens.append(r_len.cpu())
        cand_lcps.append(lcp.cpu())
        cand_pre_lcps.append(pre_lcp.cpu())

    if idx % 200 == 0 or idx == len(items):
      dt = time.perf_counter() - t0
      print(
        f"[extract] {idx}/{len(items)} rows ({dt:.1f}s), "
        f"anchors={len(anchor_meta)}, cands={len(cand_acc)}",
        flush=True,
      )

  if not cand_feats:
    raise RuntimeError("No copy candidates extracted")
  return {
    "feat": torch.cat(cand_feats, dim=0),
    "r_len": torch.cat(cand_rlens, dim=0),
    "lcp": torch.cat(cand_lcps, dim=0),
    "pre_lcp": torch.cat(cand_pre_lcps, dim=0),
    "acc": torch.tensor(cand_acc, dtype=torch.float32),
    "aid": [a for a, _ in cand_aid],
    "l_sc": [sc for _, sc in cand_aid],
    "anchors": anchor_meta,
  }

def _build_anchor_groups(data, top_k):
  by_aid = defaultdict(list)
  for ci, aid in enumerate(data["aid"]):
    by_aid[aid].append(ci)
  groups = []
  g_n = len(by_aid)
  pad_cidx = torch.zeros((g_n, top_k), dtype=torch.long)
  pad_mask = torch.zeros((g_n, top_k), dtype=torch.bool)
  pad_e_ds = torch.empty(g_n, dtype=torch.float32)
  pad_acc_ds = torch.empty(g_n, dtype=torch.float32)
  for gi, (aid, cidx) in enumerate(sorted(by_aid.items())):
    dom, _, acc_ds, e_ds, _ = data["anchors"][aid]
    sub = cidx[:top_k]
    groups.append((dom, sub, float(e_ds), float(acc_ds)))
    pad_cidx[gi, : len(sub)] = torch.tensor(sub, dtype=torch.long)
    pad_mask[gi, : len(sub)] = True
    pad_e_ds[gi] = float(e_ds)
    pad_acc_ds[gi] = float(acc_ds)
  pad = {
    "cidx": pad_cidx,
    "mask": pad_mask,
    "e_ds": pad_e_ds,
    "acc_ds": pad_acc_ds,
  }
  return groups, pad

SAMPLED_DOMS = ("literature", "code", "contract")
SAMPLED_DOM_CAP = 50_000
BUCKET_NAMES = ("ds_wins", "top24_upset", "top1_long", "top1_short")

def _stratify_groups(groups, data):
  acc = data["acc"]
  top1_accs = []
  for _, cidx, _, acc_ds in groups:
    c0 = cidx[0]
    upset = (
      len(cidx) >= 2
      and max(float(acc[c]) for c in cidx[1:]) > float(acc[c0])
    )
    if not upset and float(acc[c0]) >= acc_ds:
      top1_accs.append(float(acc[c0]))
  med_acc = float(torch.tensor(top1_accs).median()) if top1_accs else 16.0

  by_dom = defaultdict(list)
  bkt_id = torch.empty(len(groups), dtype=torch.long)
  bkt_counts = [0] * len(BUCKET_NAMES)
  for gi, (dom, cidx, _, acc_ds) in enumerate(groups):
    c0 = cidx[0]
    max_copy_acc = max(float(acc[c]) for c in cidx)
    if acc_ds > max_copy_acc:
      bid = 0
    elif (
      len(cidx) >= 2
      and max(float(acc[c]) for c in cidx[1:]) > float(acc[c0])
    ):
      bid = 1
    elif float(acc[c0]) >= med_acc:
      bid = 2
    else:
      bid = 3
    by_dom[dom].append(gi)
    bkt_id[gi] = bid
    bkt_counts[bid] += 1

  dom_counts = {d: len(by_dom[d]) for d in DOMAINS if d in by_dom}
  print(f"[train domains] {dom_counts}", flush=True)
  print(
    f"[train buckets] med_acc={med_acc:.1f} "
    f"{dict(zip(BUCKET_NAMES, bkt_counts))}",
    flush=True,
  )
  return dict(by_dom), bkt_id, med_acc

def _sample_epoch(by_dom, rng):
  ep_gids = []
  for dom, pool in by_dom.items():
    if dom in SAMPLED_DOMS:
      ep_gids.extend(rng.sample(pool, min(SAMPLED_DOM_CAP, len(pool))))
    else:
      ep_gids.extend(pool)
  return ep_gids

def _fit_norm_train(router, pad_gpu, tr_gpu, dev, chunk=65536):
  n = pad_gpu["cidx"].size(0)
  d = router.mean.numel()
  s1 = torch.zeros(d, dtype=torch.float64, device=dev)
  s2 = torch.zeros(d, dtype=torch.float64, device=dev)
  cnt = 0
  for i in range(0, n, chunk):
    j = min(n, i + chunk)
    ci = pad_gpu["cidx"][i:j]
    mk = pad_gpu["mask"][i:j]
    x = router.featurize(
      tr_gpu["feat"][ci], mk, tr_gpu["r_len"][ci],
      tr_gpu["lcp"][ci], tr_gpu["pre_lcp"][ci],
    )
    xv = x[mk].double()
    s1 += xv.sum(dim=0)
    s2 += (xv * xv).sum(dim=0)
    cnt += xv.size(0)
  mu = s1 / max(1, cnt)
  sd = (s2 / max(1, cnt) - mu * mu).clamp_min(1e-6).sqrt()
  router.fit_norm(mu.float(), sd.float())

def _train_step(router, opt, batch_gids_t, pad_gpu, tr_gpu):
  cidx = pad_gpu["cidx"][batch_gids_t]
  cmask = pad_gpu["mask"][batch_gids_t]
  e_ds = pad_gpu["e_ds"][batch_gids_t]
  acc_ds = pad_gpu["acc_ds"][batch_gids_t]

  r_len_b = tr_gpu["r_len"][cidx]
  lcp_b = tr_gpu["lcp"][cidx]
  pre_lcp_b = tr_gpu["pre_lcp"][cidx]
  z_b = router.logits(tr_gpu["feat"][cidx], cmask, r_len_b, lcp_b, pre_lcp_b)
  rem_b = (r_len_b - lcp_b).clamp_min(0.0)
  pred_pad = (pre_lcp_b + z_b.sigmoid() * rem_b).masked_fill(~cmask, -1e9)

  rem = rem_b[cmask]
  y = ((tr_gpu["acc"][cidx][cmask] - lcp_b[cmask]) / rem.clamp_min(1.0)).clamp(
    0.0, 1.0,
  )
  reg_loss = F.binary_cross_entropy_with_logits(z_b[cmask], y)

  acc_pad = torch.where(cmask, tr_gpu["acc"][cidx], 0.0)
  scores = torch.cat((pred_pad, e_ds[:, None]), dim=1)
  accs = torch.cat((acc_pad, acc_ds[:, None]), dim=1)
  u = torch.log1p(accs)
  mk5 = torch.cat(
    (cmask, torch.ones((cmask.size(0), 1), dtype=torch.bool,
                       device=cmask.device)), dim=1,
  )
  q = torch.softmax(scores.masked_fill(~mk5, -1e9), dim=-1)
  regret_loss = (
    u.masked_fill(~mk5, -1e9).max(dim=-1).values - (q * u).sum(dim=-1)
  ).mean()

  loss = reg_loss + regret_loss
  opt.zero_grad()
  loss.backward()
  torch.nn.utils.clip_grad_norm_(router.parameters(), 2.0)
  opt.step()
  return float(loss.item())

def _build_valid_gpu(va, by_aid, dev, top_k):
  anchors = va["anchors"]
  n = len(anchors)
  dom_list = [d for d in DOMAINS if any(a[0] == d for a in anchors)]
  dom_map = {d: i for i, d in enumerate(dom_list)}

  cidx = torch.zeros((n, top_k), dtype=torch.long)
  cmask = torch.zeros((n, top_k), dtype=torch.bool)
  l_sc = torch.zeros((n, top_k), dtype=torch.float64)
  r_len = torch.zeros((n, top_k), dtype=torch.float32)
  acc = torch.zeros((n, top_k), dtype=torch.float32)
  dom_id = torch.zeros(n, dtype=torch.long)
  ds_len = torch.zeros(n, dtype=torch.float32)
  acc_ds = torch.zeros(n, dtype=torch.float32)
  e_ds = torch.zeros(n, dtype=torch.float64)

  for aid, (dom, dlen, ads, eds, _) in enumerate(anchors):
    dom_id[aid] = dom_map[dom]
    ds_len[aid] = float(dlen)
    acc_ds[aid] = float(ads)
    e_ds[aid] = float(eds)
    for j, (ci, sc, rl, ac) in enumerate(by_aid.get(aid, [])[:top_k]):
      cidx[aid, j] = ci
      cmask[aid, j] = True
      l_sc[aid, j] = float(sc)
      r_len[aid, j] = float(rl)
      acc[aid, j] = float(ac)

  return {
    "n": n,
    "dom_list": dom_list,
    "cidx": cidx.to(dev),
    "cmask": cmask.to(dev),
    "l_sc": l_sc.to(dev),
    "r_len": r_len.to(dev),
    "acc": acc.to(dev),
    "dom_id": dom_id.to(dev),
    "ds_len": ds_len.to(dev),
    "acc_ds": acc_ds.to(dev),
    "e_ds": e_ds.to(dev),
    "feat": va["feat"].to(dev),
    "r_len_flat": va["r_len"].to(dev),
    "lcp_flat": va["lcp"].to(dev),
    "pre_lcp_flat": va["pre_lcp"].to(dev),
  }

@torch.no_grad()
def _score_valid_grouped(va_gpu, router, chunk_size=65536):
  n = va_gpu["n"]
  cidx = va_gpu["cidx"]
  cmask = va_gpu["cmask"]
  feat = va_gpu["feat"]
  rl = va_gpu["r_len_flat"]
  lcp = va_gpu["lcp_flat"]
  pre = va_gpu["pre_lcp_flat"]
  out = torch.full(
    cmask.shape, -1e9, dtype=torch.float32, device=feat.device,
  )
  for i in range(0, n, chunk_size):
    j = min(n, i + chunk_size)
    ci = cidx[i:j]
    mk = cmask[i:j]
    sc = router.predict_expected(feat[ci], mk, rl[ci], lcp[ci], pre[ci])
    out[i:j] = sc.masked_fill(~mk, -1e9)
  return out

@torch.no_grad()
def _eval_valid_gpu(va_gpu, params, router, start_th, biases):
  s = params.spec
  dev = va_gpu["feat"].device
  n = va_gpu["n"]
  n_dom = len(va_gpu["dom_list"])
  th_logit = torch.tensor(start_th).logit().item()

  cand_sc = _score_valid_grouped(va_gpu, router)
  cmask = va_gpu["cmask"]

  top1_ok = cmask[:, 0] & (va_gpu["l_sc"][:, 0] > th_logit)
  filt = cmask & top1_ok[:, None]
  has_cand = filt.any(dim=1)
  best_sc, best_j = cand_sc.masked_fill(~filt, -1e9).max(dim=1)
  row_idx = torch.arange(n, device=dev)
  best_len = va_gpu["r_len"][row_idx, best_j]
  best_acc = va_gpu["acc"][row_idx, best_j]

  out = {}
  for bias in biases:
    use_copy = has_cand & ((best_sc.double() - bias) > va_gpu["e_ds"])
    chosen_len = torch.where(use_copy, best_len, va_gpu["ds_len"])
    chosen_acc = torch.where(use_copy, best_acc, va_gpu["acc_ds"])
    tok = 1.0 + chosen_acc
    cost = (
      1.0 + s.verify_cost * chosen_len
      + torch.where(chosen_acc < chosen_len, s.undo_cost, 0.0)
    )
    tok_sum = torch.zeros(n_dom, dtype=torch.float64, device=dev)
    cost_sum = torch.zeros(n_dom, dtype=torch.float64, device=dev)
    tok_sum.scatter_add_(0, va_gpu["dom_id"], tok.double())
    cost_sum.scatter_add_(0, va_gpu["dom_id"], cost.double())
    tps = tok_sum / cost_sum.clamp_min(1e-9)
    harm = float(n_dom / (1.0 / tps.clamp_min(1e-6)).sum().item())
    out[bias] = harm
  return out

def _sim_tps(chosen_len, chosen_acc, params):
  s = params.spec
  if not chosen_len:
    return 0.0
  tot_tok = sum(1 + a for a in chosen_acc)
  tot_cost = sum(
    1.0 + s.verify_cost * ln + (s.undo_cost if ac < ln else 0.0)
    for ln, ac in zip(chosen_len, chosen_acc)
  )
  return tot_tok / max(1e-9, tot_cost)

def _group_valid(data):
  by_aid = defaultdict(list)
  for ci, (aid, l_sc) in enumerate(zip(data["aid"], data["l_sc"])):
    r_len = int(data["r_len"][ci].item())
    acc = int(data["acc"][ci].item())
    by_aid[aid].append((ci, l_sc, r_len, acc))
  return dict(by_aid)

def _eval_valid(
  data, params, router=None, start_th=None, bias=0.0, med_acc=16.0,
  by_aid=None, dev=None,
):
  if start_th is None:
    start_th = params.mix.start_threshold
  cl_th = params.l_locator.start_threshold
  cl_th_logit = math.log(cl_th / (1.0 - cl_th))
  anchors = data["anchors"]
  if by_aid is None:
    by_aid = _group_valid(data)
  scores = None
  if router is not None:
    with torch.no_grad():
      scores = [0.0] * data["feat"].size(0)
      n_a = len(anchors)
      k_max = params.mix.top_k
      r_dev = next(router.parameters()).device
      for i in range(0, n_a, 65536):
        j = min(n_a, i + 65536)
        b = j - i
        ci = torch.zeros((b, k_max), dtype=torch.long)
        mk = torch.zeros((b, k_max), dtype=torch.bool)
        for off_a, aid in enumerate(range(i, j)):
          for col, item in enumerate(by_aid.get(aid, [])[:k_max]):
            ci[off_a, col] = item[0]
            mk[off_a, col] = True
        ci_d, mk_d = ci.to(r_dev), mk.to(r_dev)
        sc = router.predict_expected(
          data["feat"][ci].to(r_dev), mk_d,
          data["r_len"][ci].to(r_dev), data["lcp"][ci].to(r_dev),
          data["pre_lcp"][ci].to(r_dev),
        ).cpu()
        flat_ci = ci[mk].tolist()
        flat_sc = sc[mk].tolist()
        for idx_c, val_c in zip(flat_ci, flat_sc):
          scores[idx_c] = val_c

  th_logit = torch.tensor(start_th).logit().item()
  modes = ["DS", "CL+DS(0.5)", "Oracle(C1,DS)", "Oracle(C4,DS)"]
  if router is not None:
    modes.append("Router")

  stats = {m: defaultdict(lambda: ([], [])) for m in modes}
  buckets = defaultdict(lambda: {"n": 0, "hit_oracle": 0})
  for aid, (dom, ds_len, acc_ds, e_ds, _) in enumerate(anchors):
    raw_c = by_aid.get(aid, [])
    cands = (
      [(l_sc, r_len, acc, scores[ci]) for ci, l_sc, r_len, acc in raw_c]
      if scores is not None else
      [(l_sc, r_len, acc, 0.0) for _, l_sc, r_len, acc in raw_c]
    )
    stats["DS"][dom][0].append(ds_len)
    stats["DS"][dom][1].append(acc_ds)

    c50 = [c for c in cands if c[0] > cl_th_logit]
    if c50:
      stats["CL+DS(0.5)"][dom][0].append(c50[0][1])
      stats["CL+DS(0.5)"][dom][1].append(c50[0][2])
    else:
      stats["CL+DS(0.5)"][dom][0].append(ds_len)
      stats["CL+DS(0.5)"][dom][1].append(acc_ds)

    if cands and cands[0][2] > acc_ds:
      stats["Oracle(C1,DS)"][dom][0].append(cands[0][1])
      stats["Oracle(C1,DS)"][dom][1].append(cands[0][2])
    else:
      stats["Oracle(C1,DS)"][dom][0].append(ds_len)
      stats["Oracle(C1,DS)"][dom][1].append(acc_ds)

    best_o = max(cands, key=lambda c: c[2]) if cands else None
    if best_o is not None and best_o[2] > acc_ds:
      stats["Oracle(C4,DS)"][dom][0].append(best_o[1])
      stats["Oracle(C4,DS)"][dom][1].append(best_o[2])
    else:
      stats["Oracle(C4,DS)"][dom][0].append(ds_len)
      stats["Oracle(C4,DS)"][dom][1].append(acc_ds)

    if router is not None:
      filt = cands if (cands and cands[0][0] > th_logit) else []
      best_r = max(filt, key=lambda c: c[3]) if filt else None
      if best_r is not None and best_r[3] - bias > e_ds:
        r_acc = best_r[2]
        stats["Router"][dom][0].append(best_r[1])
        stats["Router"][dom][1].append(r_acc)
      else:
        r_acc = acc_ds
        stats["Router"][dom][0].append(ds_len)
        stats["Router"][dom][1].append(acc_ds)
      if cands:
        max_c = max(c[2] for c in cands)
        if acc_ds > max_c:
          b = "ds_wins"
        elif len(cands) >= 2 and max(c[2] for c in cands[1:]) > cands[0][2]:
          b = "top24_upset"
        elif cands[0][2] >= med_acc:
          b = "top1_long"
        else:
          b = "top1_short"
        opt_acc = max(max_c, acc_ds)
        buckets[b]["n"] += 1
        if r_acc == opt_acc:
          buckets[b]["hit_oracle"] += 1

  summary = {}
  for m in modes:
    by_dom = {
      d: round(_sim_tps(*stats[m][d], params), 4)
      for d in DOMAINS if d in stats[m]
    }
    harm = len(by_dom) / sum(1.0 / max(1e-6, v) for v in by_dom.values())
    summary[m] = {"harm": round(harm, 4), "by_dom": by_dom}
  return summary, dict(buckets)

def _print_valid_table(summary):
  modes = list(summary.keys())
  hdr = f"{'Domain':<12}" + "".join(f"{m:>14}" for m in modes)
  print(hdr, flush=True)
  for d in DOMAINS:
    if any(d in summary[m]["by_dom"] for m in modes):
      row = f"{d:<12}" + "".join(
        f"{summary[m]['by_dom'].get(d, 0.0):>14.3f}" for m in modes
      )
      print(row, flush=True)
  harm_row = f"{'HarmMean':<12}" + "".join(
    f"{summary[m]['harm']:>14.3f}" for m in modes
  )
  print(harm_row, flush=True)

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  p.add_argument("--dataset", type=Path, default=DATASET_DIR)
  p.add_argument("--cache", type=Path, default=CACHE_DIR)
  p.add_argument(
    "--l-ckpt", type=Path, default=ROOT / "checkpoints/l_locator_rl.pt",
  )
  p.add_argument(
    "--r-ckpt", type=Path, default=ROOT / "checkpoints/r_locator_ft_v2.pt",
  )
  p.add_argument(
    "--ds-ckpt", type=Path, default=ROOT / "checkpoints/dspark_chat_ft.pt",
  )
  p.add_argument(
    "--out-ckpt", type=Path,
    default=ROOT / "checkpoints/mix_router_settf.pt",
  )
  p.add_argument(
    "--out-json", type=Path,
    default=ROOT / "results/train_mix_router_settf.json",
  )
  p.add_argument(
    "--feat-cache", type=Path,
    default=ROOT / "results/mix_router_features_deepsets.pt",
  )
  p.add_argument("--max-train-per-dom", type=int, default=0)
  p.add_argument("--max-train-anchors", type=int, default=0)
  p.add_argument("--max-valid-anchors", type=int, default=0)
  args = p.parse_args([] if globals().get("JOB") is not None else None)

  params = Params()
  dev, dtype = params.runtime.device, params.runtime.dtype
  top_k = params.mix.top_k
  mix_th = params.mix.start_threshold
  min_gen_len = params.dspark.normal_size
  if args.feat_cache.is_file():
    print(f"[feat-cache] loading {args.feat_cache}", flush=True)
    cached = torch.load(args.feat_cache, map_location="cpu", weights_only=False)
    tr, va = cached["tr"], cached["va"]
  else:
    ext_model = globals().get("MODEL")
    if ext_model is not None:
      embed_tok = ext_model.model.embed_tokens
      lm_head = ext_model.lm_head
      heads = None
    else:
      heads = load_frozen_heads(args.model, dev, dtype)
      embed_tok = heads.embed_tokens
      lm_head = heads.lm_head

    l_params = replace(
      params, l_locator=replace(params.l_locator, start_threshold=mix_th),
    )
    l_loc = _load_mod(LLocator(l_params), args.l_ckpt, dev, dtype)
    r_loc = _load_mod(RLocator(params), args.r_ckpt, dev, dtype)
    dspark = _load_mod(ds_model.Model(params), args.ds_ckpt, dev, dtype)

    try:
      tr_items = _cached_items(
        args.dataset, args.cache, args.model, "train", args.max_train_per_dom,
        min_gen_len,
      )
      va_items = _cached_items(
        args.dataset, args.cache, args.model, "valid", None, min_gen_len,
      )
      print(
        f"[data] train_rows={len(tr_items)} valid_rows={len(va_items)}",
        flush=True,
      )
      tr = _extract_split(
        tr_items, l_loc, r_loc, dspark, embed_tok, lm_head, params,
        args.max_train_anchors,
      )
      va = _extract_split(
        va_items, l_loc, r_loc, dspark, embed_tok, lm_head, params,
        args.max_valid_anchors,
      )
    finally:
      del l_loc, r_loc, dspark, heads
      gc.collect()
      torch.cuda.empty_cache()

    args.feat_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tr": tr, "va": va}, args.feat_cache)
    print(f"[feat-cache] saved {args.feat_cache}", flush=True)

  if tr["feat"].size(1) > FEATURE_DIM:
    tr["feat"] = tr["feat"][:, :FEATURE_DIM].contiguous()
    va["feat"] = va["feat"][:, :FEATURE_DIM].contiguous()
    print(f"[feat] sliced to {FEATURE_DIM} dims", flush=True)

  va_by_aid = _group_valid(va)
  ceilings, _ = _eval_valid(va, params, by_aid=va_by_aid)
  _print_valid_table(ceilings)

  groups, pad = _build_anchor_groups(tr, top_k)
  by_dom, _, med_acc = _stratify_groups(groups, tr)
  dom_map = {d: i for i, d in enumerate(DOMAINS)}

  tr_gpu = {
    k: v.to(dev) if k in ("feat", "r_len", "lcp", "pre_lcp", "acc") else v
    for k, v in tr.items()
  }
  pad_gpu = {k: v.to(dev) for k, v in pad.items()}
  va_gpu = _build_valid_gpu(va, va_by_aid, dev, top_k)

  dom_pools = [
    torch.tensor(by_dom[d], dtype=torch.long, device=dev)
    for d in DOMAINS if d in by_dom
  ]
  for i in range(len(dom_pools)):
    p = dom_pools[i]
    dom_pools[i] = p[torch.randperm(p.numel(), device=dev)]
  dom_pos = [0] * len(dom_pools)
  per_dom = 2048

  def _next_batch():
    parts = []
    for i, pool in enumerate(dom_pools):
      p0 = dom_pos[i]
      if p0 + per_dom > pool.numel():
        pool = pool[torch.randperm(pool.numel(), device=dev)]
        dom_pools[i] = pool
        p0 = 0
      parts.append(pool[p0 : p0 + per_dom])
      dom_pos[i] = p0 + per_dom
    return torch.cat(parts, dim=0)

  torch.manual_seed(SEED)
  router = CopyConfHead().to(dev)
  _fit_norm_train(router, pad_gpu, tr_gpu, dev)
  ema_m = copy.deepcopy(router).eval()

  best_state = None
  try:
    eval_bs = (-1.4, -1.2, -1.1, -1.0, -0.9, -0.8, 0.0)
    steps, lr = 5000, 1.5e-3
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    best_h = -1.0
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
      router.train()
      batch_t = _next_batch()
      loss_val = _train_step(router, opt, batch_t, pad_gpu, tr_gpu)
      sched.step()
      with torch.no_grad():
        for ep, p in zip(ema_m.parameters(), router.parameters()):
          ep.mul_(0.996).add_(p, alpha=0.004)

      if step % 500 == 0 or step == steps:
        ema_m.eval()
        res_b = _eval_valid_gpu(va_gpu, params, ema_m, mix_th, eval_bs)
        b_best = max(res_b, key=res_b.get)
        harm = res_b[b_best]
        if harm > best_h:
          best_h = harm
          best_state = {
            k: v.cpu().clone() for k, v in ema_m.state_dict().items()
          }
        dt = time.perf_counter() - t0
        print(
          f"[step {step:4d}] loss={loss_val:.4f} harm={harm:.4f} "
          f"(bias={b_best:+.1f}) best={best_h:.4f} ({dt:.1f}s)",
          flush=True,
        )
    router.load_state_dict(best_state)
    router.to(dev).eval()

    ths = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
    biases = (-1.5, -1.2, -1.1, -1.0, -0.9, -0.8, -0.5, 0.0)
    best_th, best_bias, best_sw = mix_th, 0.0, -1.0
    b0_th, b0_harm = mix_th, -1.0
    for th in ths:
      res_b = _eval_valid_gpu(va_gpu, params, router, th, biases)
      if res_b[0.0] > b0_harm:
        b0_th, b0_harm = th, res_b[0.0]
      for b, h in res_b.items():
        if h > best_sw:
          best_th, best_bias, best_sw = th, b, h

    r_b0, bkt_b0 = _eval_valid(
      va, params, router, start_th=b0_th, bias=0.0,
      med_acc=med_acc, by_aid=va_by_aid, dev=dev,
    )
    assert abs(b0_harm - r_b0["Router"]["harm"]) < 1e-3, (
      f"GPU/CPU eval mismatch: {b0_harm} vs {r_b0['Router']['harm']}"
    )
    r_best, bkt_best = _eval_valid(
      va, params, router, start_th=best_th, bias=best_bias,
      med_acc=med_acc, by_aid=va_by_aid, dev=dev,
    )
    best_cfg = (
      best_th, best_bias, r_best["Router"]["harm"], bkt_best, r_best,
      b0_th, r_b0["Router"]["harm"], r_b0["Router"]["by_dom"], bkt_b0,
    )
  finally:
    del tr_gpu, pad_gpu, va_gpu, router, ema_m
    gc.collect()
    torch.cuda.empty_cache()

  _print_valid_table(best_cfg[4])
  args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
  torch.save(best_state, args.out_ckpt)
  out = {
    "ceilings": ceilings,
    "best_start_threshold": best_cfg[0],
    "best_copy_bias": best_cfg[1],
    "best_router_harm": best_cfg[2],
    "best_router_by_dom": best_cfg[4]["Router"]["by_dom"],
    "valid_buckets": best_cfg[3],
    "bias0_start_threshold": best_cfg[5],
    "bias0_router_harm": best_cfg[6],
    "bias0_router_by_dom": best_cfg[7],
    "bias0_valid_buckets": best_cfg[8],
  }
  args.out_json.parent.mkdir(parents=True, exist_ok=True)
  args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
  print(
    f"[done] th={best_cfg[0]} bias={best_cfg[1]} harm={best_cfg[2]} "
    f"(bias0: th={best_cfg[5]} harm={best_cfg[6]})",
    flush=True,
  )

if __name__ == "__main__" or globals().get("JOB") is not None:
  main()
