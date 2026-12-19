from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import evo_infer.params as params_mod
from evo_infer.engine.llm import LLM
from scripts.bench_evo_infer_ar import run_group
from scripts.bench_vllm_ar import (
  DATASET_DIR, DISPLAY_NAMES, build_summary, load_test_groups,
)

def _build_params(job, gpu_mem, spec_ov, l_ov, r_ov, cg_ov, mix_ov):
  d = params_mod.Params()
  rt = replace(d.runtime, max_tot_tokens=job.get("max_len", 16384))
  sc = replace(d.scheduler, max_seqs=job.get("batch_size", 16))
  ca = replace(d.cache, gpu_memory_utilization=gpu_mem)
  return params_mod.Params(
    runtime=rt,
    scheduler=sc,
    cache=ca,
    spec=replace(d.spec, **spec_ov) if spec_ov else d.spec,
    l_locator=replace(d.l_locator, **l_ov) if l_ov else d.l_locator,
    r_locator=replace(d.r_locator, **r_ov) if r_ov else d.r_locator,
    copygen=replace(d.copygen, **cg_ov) if cg_ov else d.copygen,
    mix=replace(d.mix, **mix_ov) if mix_ov else d.mix,
  )

def _eval_cfg(
  model, groups, domains, limit, job, gpu_mem,
  spec_ov=None, l_ov=None, r_ov=None, cg_ov=None, mix_ov=None,
  collect_stats=False,
):
  params = _build_params(job, gpu_mem, spec_ov, l_ov, r_ov, cg_ov, mix_ov)
  model.params = params
  llm = None
  try:
    gc.collect()
    torch.cuda.empty_cache()
    llm = LLM(model, params)
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()
    st = None
    if collect_stats:
      torch.cuda.reset_peak_memory_stats()
      st = {
        "trie_calls": 0, "graph_hits": 0, "graph_fallbacks": 0, "trie_ms": 0.0,
      }
      draft = llm.drafter.model.draft
      tgraph = llm.drafter.trie_graph
      orig_batch = draft.score_trie_batch
      orig_run = tgraph.run if tgraph is not None else None

      def _sync():
        torch.cuda.synchronize()
        return time.perf_counter()

      def wrap_graph(btables, ctx_lens, packed_tries):
        t0 = _sync()
        out = orig_run(btables, ctx_lens, packed_tries)
        st["trie_ms"] += (_sync() - t0) * 1e3
        st["trie_calls"] += 1
        st["graph_hits" if out is not None else "graph_fallbacks"] += 1
        return out

      def wrap_batch(
        cache, btables, ctx_lens, packed_tries, embed_tok, lm_head,
      ):
        t0 = _sync()
        out = orig_batch(
          cache, btables, ctx_lens, packed_tries, embed_tok, lm_head,
        )
        st["trie_ms"] += (_sync() - t0) * 1e3
        if orig_run is None:
          st["trie_calls"] += 1
          st["graph_fallbacks"] += 1
        return out

      draft.score_trie_batch = wrap_batch
      if tgraph is not None:
        tgraph.run = wrap_graph
    raw = {}
    for dom in domains:
      for mode in ("cot_on", "cot_off"):
        items = groups.get((dom, mode), [])
        if limit is not None:
          items = items[:limit]
        if items:
          raw[(dom, mode)] = run_group(llm, items, params)
    summary = build_summary(raw)
    if collect_stats:
      st["peak_mem_mib"] = round(
        torch.cuda.max_memory_allocated() / (1024 ** 2), 1,
      )
      return summary, st
    return summary
  finally:
    del llm
    gc.collect()
    torch.cuda.empty_cache()

def _run_copy_locator(run_one):
  l_ckpt = str(ROOT / "checkpoints/l_locator_rl.pt")
  r_v2 = str(ROOT / "checkpoints/r_locator_ft_v2.pt")
  r_rl = str(ROOT / "checkpoints/r_locator_rl.pt")

  def cl_spec(r_ckpt):
    return {
      "mode": "copy_locator",
      "l_ckpt": l_ckpt,
      "r_ckpt": r_ckpt,
    }

  # 2a: sweep start_threshold on R_v2 (stop=0.30)
  runs_2a = []
  for th in (0.50, 0.60, 0.70):
    runs_2a.append(run_one(
      f"2a_rv2_th{th:.2f}_stop0.30",
      cl_spec(r_v2), {"start_threshold": th},
      {"stop_threshold": 0.30},
    ))
  if max(runs_2a, key=lambda r: r["overall_tok_s"]) is runs_2a[-1]:
    runs_2a.append(run_one(
      "2a_rv2_th0.75_stop0.30",
      cl_spec(r_v2), {"start_threshold": 0.75},
      {"stop_threshold": 0.30},
    ))
  best_2a = max(runs_2a, key=lambda r: r["overall_tok_s"])
  th_best = best_2a["l_locator"]["start_threshold"]

  # 2b: sweep R_v2 stop_threshold at th_best
  runs_2b = [best_2a]
  for stop in (0.20, 0.40):
    runs_2b.append(run_one(
      f"2b_rv2_th{th_best:.2f}_stop{stop:.2f}",
      cl_spec(r_v2), {"start_threshold": th_best},
      {"stop_threshold": stop},
    ))
  best_rv2 = max(runs_2b, key=lambda r: r["overall_tok_s"])

  # 2c: sweep R_rl stop_threshold (< 0.30)
  runs_2c = []
  for stop in (0.10, 0.15, 0.20):
    runs_2c.append(run_one(
      f"2c_rrl_th{th_best:.2f}_stop{stop:.2f}",
      cl_spec(r_rl), {"start_threshold": th_best},
      {"stop_threshold": stop},
    ))
  best_rrl = max(runs_2c, key=lambda r: r["overall_tok_s"])
  return max((best_rv2, best_rrl), key=lambda r: r["overall_tok_s"])

def _run_copygen(run_one):
  cg_ckpt = str(ROOT / "checkpoints/copygen.pt")
  runs = []
  for th in (0.30, 0.50, 0.70, 0.85):
    runs.append(run_one(
      f"cg_th{th:.2f}",
      {"mode": "copygen", "copygen_ckpt": cg_ckpt},
      cg_ov={"trigger_threshold": th},
    ))
  return max(runs, key=lambda r: r["overall_tok_s"])

def _run_dspark(run_one, job):
  ds_ckpt = str(ROOT / "checkpoints/dspark_chat_ft.pt")

  def ds_spec(v, u, e=0.0, mb=0):
    return {
      "mode": "dspark",
      "dspark_ckpt": ds_ckpt,
      "verify_cost": v,
      "undo_cost": u,
      "eager_cost": e,
      "max_batch_draft": mb,
    }

  seen = {}

  def cached(tag, v, u, e=0.0, mb=0):
    key = (round(v, 5), round(u, 5), round(e, 5), mb)
    if key not in seen:
      seen[key] = run_one(tag, ds_spec(v, u, e, mb))
    return seen[key]

  # S1: default vs physical anchor (with and without eager_cost)
  s1 = [cached("s1_default", 0.003, 0.01, 0.0)]
  anchor = job.get("phys_anchor")
  if anchor:
    va, ua, ea = anchor
    s1.append(cached("s1_anchor", va, ua, ea))
    if ea > 0.0:
      s1.append(cached("s1_anchor_e0", va, ua, 0.0))
  best_s1 = max(s1, key=lambda r: r["overall_tok_s"])
  v0 = best_s1["spec"]["verify_cost"]
  e0 = best_s1["spec"]["eager_cost"]

  # S2: sweep undo_cost at (v0, e0)
  s2 = [
    cached(f"s2_v{v0:.3f}_u{u:.3f}", v0, u, e0)
    for u in (0.02, 0.06, 0.10)
  ] + [best_s1]
  best_s2 = max(s2, key=lambda r: r["overall_tok_s"])
  u_best = best_s2["spec"]["undo_cost"]

  # S3: sweep verify_cost at (u_best, e0)
  s3 = [
    cached(f"s3_v{v:.3f}_u{u_best:.3f}", v, u_best, e0)
    for v in (0.001, 0.005, 0.015)
  ] + [best_s2]
  best_s3 = max(s3, key=lambda r: r["overall_tok_s"])

  if job.get("sweep_cap"):
    sp = best_s3["spec"]
    cands = [best_s3] + [
      cached(
        f"s4_mb{mb}", sp["verify_cost"], sp["undo_cost"], sp["eager_cost"], mb,
      )
      for mb in (64, 96)
    ]
    return max(cands, key=lambda r: r["overall_tok_s"])
  return best_s3

def _run_mix(run_one):
  sp = {
    "mode": "mix",
    "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
    "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
    "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
  }
  # M1: sweep mix.uncertain at start_threshold=0.50, min_check_depth=2
  m1 = [
    run_one(
      f"m1_u{u:.2f}_d2_th0.50", sp, l_ov={"start_threshold": 0.50},
      mix_ov={"uncertain": u, "min_check_depth": 2},
    )
    for u in (0.01, 0.03, 0.05, 0.10, 0.20)
  ]
  if max(m1, key=lambda r: r["overall_tok_s"]) is m1[-1]:
    for u in (0.30, 0.40):
      m1.append(run_one(
        f"m1_u{u:.2f}_d2_th0.50", sp, l_ov={"start_threshold": 0.50},
        mix_ov={"uncertain": u, "min_check_depth": 2},
      ))
  best_m1 = max(m1, key=lambda r: r["overall_tok_s"])
  u_best = best_m1["mix"]["uncertain"]

  # M1b: compare min_check_depth=3 at winning uncertain
  m1b = [
    best_m1,
    run_one(
      f"m1b_u{u_best:.2f}_d3_th0.50", sp, l_ov={"start_threshold": 0.50},
      mix_ov={"uncertain": u_best, "min_check_depth": 3},
    ),
  ]
  best_dep = max(m1b, key=lambda r: r["overall_tok_s"])
  dep_best = best_dep["mix"]["min_check_depth"]

  # M2: sweep relaxed start_threshold at winning (uncertain, min_check_depth)
  m2 = [best_dep] + [
    run_one(
      f"m2_u{u_best:.2f}_d{dep_best}_th{th:.2f}", sp,
      l_ov={"start_threshold": th},
      mix_ov={"uncertain": u_best, "min_check_depth": dep_best},
    )
    for th in (0.30, 0.20)
  ]
  return max(m2, key=lambda r: r["overall_tok_s"])

def _run_mix_v2(run_one):
  sp = {
    "mode": "mix",
    "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
    "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
    "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
  }
  seen = {}

  def cached(tag, start, cand, bypass, u):
    cand = min(cand, start)
    key = (round(start, 3), round(cand, 3), round(bypass, 3), round(u, 3))
    if key not in seen:
      seen[key] = run_one(
        tag, sp, l_ov={"start_threshold": start},
        mix_ov={
          "uncertain": u, "min_check_depth": 2,
          "cand_threshold": cand, "bypass_threshold": bypass,
        },
      )
    return seen[key]

  # Stage 1: cand_threshold at start=0.50, bypass=1.0, u=0.03
  s1 = [
    cached(f"s1_c{c:.2f}_b1.00_u0.03", 0.50, c, 1.0, 0.03)
    for c in (0.0, 0.15, 0.30, 0.50)
  ]
  c_best = max(s1, key=lambda r: r["overall_tok_s"])["mix"]["cand_threshold"]

  # Stage 2: (bypass_threshold, uncertain) 2D grid
  s2 = [cached(f"s1_c{c_best:.2f}_b1.00_u0.03", 0.50, c_best, 1.0, 0.03)]
  for b in (0.80, 0.90):
    for u in (0.03, 0.06, 0.10):
      s2.append(cached(
        f"s2_c{c_best:.2f}_b{b:.2f}_u{u:.2f}", 0.50, c_best, b, u,
      ))
  best2 = max(s2, key=lambda r: r["overall_tok_s"])
  b_best = best2["mix"]["bypass_threshold"]
  u_best = best2["mix"]["uncertain"]
  if b_best == 0.80:
    s2.append(cached(
      f"s2_c{c_best:.2f}_b0.75_u{u_best:.2f}", 0.50, c_best, 0.75, u_best,
    ))
  if u_best == 0.10:
    s2.append(cached(
      f"s2_c{c_best:.2f}_b{b_best:.2f}_u0.15", 0.50, c_best, b_best, 0.15,
    ))
  best2 = max(s2, key=lambda r: r["overall_tok_s"])
  b_best = best2["mix"]["bypass_threshold"]
  u_best = best2["mix"]["uncertain"]

  # Stage 3: start_threshold
  s3 = [best2] + [
    cached(
      f"s3_th{th:.2f}_c{min(c_best, th):.2f}_b{b_best:.2f}_u{u_best:.2f}",
      th, c_best, b_best, u_best,
    )
    for th in (0.35, 0.25)
  ]
  return max(s3, key=lambda r: r["overall_tok_s"])

def _score_no_dsoff(rec):
  res = rec["results"]
  toks = sum(
    v["output_tokens"]
    for m in ("cot_on", "cot_off")
    for d, v in res.get(m, {}).items()
    if d != "Overall" and not (m == "cot_off" and d == "dspark")
  )
  secs = sum(
    v["wall_time_s"]
    for m in ("cot_on", "cot_off")
    for d, v in res.get(m, {}).items()
    if d != "Overall" and not (m == "cot_off" and d == "dspark")
  )
  return toks / secs if secs > 0 else rec["overall_tok_s"]

def _run_mix_v3(run_one):
  sp = {
    "mode": "mix",
    "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
    "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
    "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
  }
  s1 = [
    run_one(
      f"v3_s1_p{p:.2f}_th0.50", sp,
      l_ov={"start_threshold": 0.50}, mix_ov={"p_min": p},
    )
    for p in (0.05, 0.10, 0.20, 0.30)
  ]
  best1 = max(s1, key=_score_no_dsoff)
  p_best = best1["mix"]["p_min"]
  s2 = [best1] + [
    run_one(
      f"v3_s2_p{p_best:.2f}_th{th:.2f}", sp,
      l_ov={"start_threshold": th}, mix_ov={"p_min": p_best},
    )
    for th in (0.35, 0.25)
  ]
  return max(s2, key=_score_no_dsoff)

def _run_mix_v2_focus(run_one):
  sp = {
    "mode": "mix",
    "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
    "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
    "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
  }
  runs = [
    run_one(
      f"f_c{c:.2f}_b{b:.2f}_u0.03", sp,
      l_ov={"start_threshold": 0.50},
      mix_ov={
        "uncertain": 0.03, "min_check_depth": 2,
        "cand_threshold": c, "bypass_threshold": b,
      },
    )
    for c in (0.30, 0.50) for b in (0.80, 0.75)
  ]
  return max(runs, key=lambda r: r["overall_tok_s"])

def main():
  model = globals()["MODEL"]
  job = globals()["JOB"]
  domains = tuple(job.get("domains") or ("code", "codex", "chatgpt"))
  limit = job.get("limit", 16)
  gpu_mem = job.get("gpu_memory_utilization", 0.85)
  task = job.get("task", "copy_locator")
  out_path = Path(job["out"])
  out_path.parent.mkdir(parents=True, exist_ok=True)
  log_path = job.get("log")
  log_fp = Path(log_path).open("w", encoding="utf-8") if log_path else None

  def emit(msg):
    print(msg, flush=True)
    if log_fp is not None:
      log_fp.write(msg + "\n")
      log_fp.flush()

  groups = load_test_groups(
    Path(job.get("dataset_dir", DATASET_DIR)), split="valid",
  )
  runs = []

  def save(best=None):
    payload = {
      "split": "valid",
      "task": task,
      "domains": list(domains),
      "limit": limit,
      "runs": runs,
      "best": best,
    }
    out_path.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
    )

  def run_one(
    tag, spec_ov=None, l_ov=None, r_ov=None, cg_ov=None, mix_ov=None,
    collect_stats=False,
  ):
    cancel = Path("/tmp/evo_worker_queue/CANCEL")
    if cancel.is_file():
      cancel.unlink(missing_ok=True)
      raise RuntimeError("Cancelled via /tmp/evo_worker_queue/CANCEL")
    emit(f"=== RUN {tag} ===")
    res = _eval_cfg(
      model, groups, domains, limit, job, gpu_mem,
      spec_ov, l_ov, r_ov, cg_ov, mix_ov, collect_stats=collect_stats,
    )
    summary, st = res if collect_stats else (res, None)
    overall = summary["all"]["Overall"]["output_tok_s"]
    parts = [
      f"{k}({m[:3]})={summary[m][k]['output_tok_s']:.1f}"
      for d in domains for m in ("cot_on", "cot_off")
      for k in (DISPLAY_NAMES[d],) if k in summary.get(m, {})
    ]
    emit(f"  Overall={overall:.1f} | " + " ".join(parts))
    if st is not None:
      tc = max(1, st["trie_calls"])
      emit(
        f"  trie_calls={st['trie_calls']} hits={st['graph_hits']} "
        f"fb={st['graph_fallbacks']} trie={st['trie_ms']/tc:5.2f}ms/call | "
        f"peak={st['peak_mem_mib']} MiB",
      )
    rec = {
      "tag": tag,
      "spec": spec_ov,
      "l_locator": l_ov,
      "r_locator": r_ov,
      "copygen": cg_ov,
      "mix": mix_ov,
      "overall_tok_s": overall,
      "results": summary,
    }
    if st is not None:
      rec["stats"] = st
    runs.append(rec)
    save()
    return rec

  try:
    if task == "copygen":
      best = _run_copygen(run_one)
    elif task == "dspark":
      best = _run_dspark(run_one, job)
    elif task == "mix":
      best = _run_mix(run_one)
    elif task == "mix_v2":
      best = _run_mix_v2(run_one)
    elif task == "mix_v2_focus":
      best = _run_mix_v2_focus(run_one)
    elif task == "mix_v3":
      best = _run_mix_v3(run_one)
    elif task == "mix_eval":
      sp = {
        "mode": "mix",
        "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
        "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
        "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
      }
      best = run_one(
        "mix_eval", sp, l_ov=job.get("l_ov"), mix_ov=job.get("mix_ov"),
        collect_stats=True,
      )
    elif task == "cl_dspark_eval":
      sp = {
        "mode": "copy_locator+dspark",
        "l_ckpt": str(ROOT / "checkpoints/l_locator_rl.pt"),
        "r_ckpt": str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
        "dspark_ckpt": str(ROOT / "checkpoints/dspark_chat_ft.pt"),
      }
      best = run_one("cl_dspark_eval", sp)
    else:
      best = _run_copy_locator(run_one)
    save(best)
    emit(f"BEST: {best['tag']} overall={best['overall_tok_s']:.1f}")
  finally:
    if log_fp is not None:
      log_fp.close()

main()
