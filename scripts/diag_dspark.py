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

def _cleanup():
  gc.collect()
  torch.cuda.empty_cache()

def _make_params(use_graph, max_batch_draft, v, u, e, gpu_mem):
  d = params_mod.Params()
  return params_mod.Params(
    runtime=replace(d.runtime, max_tot_tokens=16384),
    scheduler=replace(d.scheduler, max_seqs=16),
    cache=replace(d.cache, gpu_memory_utilization=gpu_mem),
    spec=replace(
      d.spec,
      mode="dspark",
      dspark_ckpt=str(ROOT / "checkpoints/dspark_chat_ft.pt"),
      verify_cost=v,
      undo_cost=u,
      eager_cost=e,
      max_batch_draft=max_batch_draft,
    ),
    dspark=replace(d.dspark, use_cuda_graph=use_graph),
  )

def _timed_run(
  model, groups, domains, limit, use_graph, max_batch_draft, gpu_mem,
):
  params = _make_params(use_graph, max_batch_draft, 0.003, 0.01, 0.0, gpu_mem)
  model.params = params
  llm = LLM(model, params)
  try:
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()
    stats = {
      "steps": 0, "graph_steps": 0, "eager_steps": 0,
      "draft_ms": 0.0, "commit_ms": 0.0, "graph27b_ms": 0.0,
      "eager27b_ms": 0.0, "snap_ms": 0.0, "replay_ms": 0.0,
      "draft_toks": 0, "acc_toks": 0, "fail_seqs": 0,
    }
    orig_propose = llm.drafter.propose
    orig_commit = llm.drafter.commit
    orig_dg = llm.decode_graph.run
    orig_model = llm.model
    orig_snap = llm.cache.snapshot_gdn
    orig_restore = llm.cache.restore_gdn
    orig_replay = llm._replay_gdn
    orig_verify = llm._verify

    def _sync():
      torch.cuda.synchronize()
      return time.perf_counter()

    def wrap_propose(list_seq, budget, temp):
      t0 = _sync()
      extras, dprobs = orig_propose(list_seq, budget, temp)
      stats["draft_ms"] += (_sync() - t0) * 1e3
      stats["steps"] += 1
      if extras:
        stats["eager_steps"] += 1
        stats["draft_toks"] += sum(len(v) for v in extras.values())
      else:
        stats["graph_steps"] += 1
      return extras, dprobs

    def wrap_commit(list_seq, final_h, sel_h, ctx):
      t0 = _sync()
      out = orig_commit(list_seq, final_h, sel_h, ctx)
      stats["commit_ms"] += (_sync() - t0) * 1e3
      return out

    def wrap_dg(list_seq, return_full=False):
      t0 = _sync()
      out = orig_dg(list_seq, return_full=return_full)
      stats["graph27b_ms"] += (_sync() - t0) * 1e3
      return out

    def wrap_model(ctx, cache, last_only=False):
      t0 = _sync()
      out = orig_model(ctx, cache, last_only=last_only)
      if not last_only:
        stats["eager27b_ms"] += (_sync() - t0) * 1e3
      return out
    wrap_model.model = orig_model.model

    def wrap_snap(gdn_ids):
      t0 = _sync()
      out = orig_snap(gdn_ids)
      stats["snap_ms"] += (_sync() - t0) * 1e3
      return out

    def wrap_restore(ids, snap):
      t0 = _sync()
      out = orig_restore(ids, snap)
      stats["replay_ms"] += (_sync() - t0) * 1e3
      return out

    def wrap_replay(ids, spans, trace):
      t0 = _sync()
      out = orig_replay(ids, spans, trace)
      stats["replay_ms"] += (_sync() - t0) * 1e3
      return out

    def wrap_verify(list_seq, ctx, logits, extras, dprobs):
      c_spans, r_ids, r_spans = orig_verify(
        list_seq, ctx, logits, extras, dprobs,
      )
      for s, e in c_spans:
        stats["acc_toks"] += max(0, (e - s) - 1)
      stats["fail_seqs"] += len(r_ids)
      return c_spans, r_ids, r_spans

    llm.drafter.propose = wrap_propose
    llm.drafter.commit = wrap_commit
    llm.decode_graph.run = wrap_dg
    llm.model = wrap_model
    llm.cache.snapshot_gdn = wrap_snap
    llm.cache.restore_gdn = wrap_restore
    llm._replay_gdn = wrap_replay
    llm._verify = wrap_verify

    raw = {}
    for dom in domains:
      for mode in ("cot_on", "cot_off"):
        items = groups.get((dom, mode), [])[:limit]
        if items:
          raw[(dom, mode)] = run_group(llm, items, params)
    return build_summary(raw), stats
  finally:
    if llm.drafter is not None:
      llm.drafter.propose = orig_propose
      llm.drafter.commit = orig_commit
    llm.decode_graph.run = orig_dg
    llm.model = orig_model
    llm.cache.snapshot_gdn = orig_snap
    llm.cache.restore_gdn = orig_restore
    llm._replay_gdn = orig_replay
    llm._verify = orig_verify
    del llm
    _cleanup()

def _time_ar_step(model, items, gpu_mem):
  d = params_mod.Params()
  params = params_mod.Params(
    runtime=replace(d.runtime, max_tot_tokens=16384),
    scheduler=replace(d.scheduler, max_seqs=16),
    cache=replace(d.cache, gpu_memory_utilization=gpu_mem),
    spec=replace(d.spec, mode="none"),
  )
  model.params = params
  llm = LLM(model, params)
  try:
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()
    st = {"steps": 0, "ms": 0.0}
    orig_dg = llm.decode_graph.run

    def wrap_dg(list_seq, return_full=False):
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      out = orig_dg(list_seq, return_full=return_full)
      torch.cuda.synchronize()
      st["ms"] += (time.perf_counter() - t0) * 1e3
      st["steps"] += 1
      return out

    llm.decode_graph.run = wrap_dg
    toks = [x[0] for x in items[:16]]
    llm.generate(toks, [64] * len(toks))
    return st["ms"] / max(1, st["steps"])
  finally:
    llm.decode_graph.run = orig_dg
    del llm
    _cleanup()

def _check_parity(model, items, gpu_mem):
  toks = [x[0] for x in items[:8]]
  gens = [128] * len(toks)
  outs = []
  for use_g in (False, True):
    params = _make_params(use_g, 0, 0.003, 0.01, 0.0, gpu_mem)
    model.params = params
    llm = LLM(model, params)
    try:
      llm.generate([[1, 2, 3, 4]], [16])
      torch.cuda.synchronize()
      outs.append(llm.generate(toks, gens))
    finally:
      del llm
      gc.collect()
      torch.cuda.empty_cache()
  assert outs[0] == outs[1], "Parity mismatch between Eager and DraftGraph!"
  return len(toks)

def main():
  model = globals()["MODEL"]
  job = globals()["JOB"]
  gpu_mem = job.get("gpu_memory_utilization", 0.85)
  out_path = Path(job["out"])
  out_path.parent.mkdir(parents=True, exist_ok=True)
  log_path = job.get("log")
  log_fp = Path(log_path).open("w", encoding="utf-8") if log_path else None

  def emit(msg):
    print(msg, flush=True)
    if log_fp is not None:
      log_fp.write(msg + "\n")
      log_fp.flush()

  try:
    groups = load_test_groups(
      Path(job.get("dataset_dir", DATASET_DIR)), split="valid",
    )
    _cleanup()
    n_par = _check_parity(model, groups[("code", "cot_on")], gpu_mem)
    emit(f"PARITY_OK ({n_par} prompts identical between Eager and DraftGraph)")

    _cleanup()
    ar_g27b_ms = _time_ar_step(model, groups[("code", "cot_on")], gpu_mem)
    emit(f"AR_G27B_MS: {ar_g27b_ms:.3f}ms/step")

    def _fmt(name, s, st):
      n = max(1, st["steps"])
      ne = max(1, st["eager_steps"])
      g27 = (
        f"{st['graph27b_ms']/st['graph_steps']:5.2f}ms"
        if st["graph_steps"] > 0 else "  N/A  "
      )
      ov = s["all"]["Overall"]["output_tok_s"]
      return (
        f"{name:14s} | overall={ov:6.1f} | steps={n} "
        f"(g={st['graph_steps']} e={st['eager_steps']}) | "
        f"draft={st['draft_ms']/n:5.2f}ms commit={st['commit_ms']/n:4.2f}ms "
        f"g27b={g27} "
        f"e27b={st['eager27b_ms']/ne:5.2f}ms "
        f"snap={st['snap_ms']/ne:4.2f}ms replay={st['replay_ms']/ne:4.2f}ms | "
        f"dr={st['draft_toks']/ne:4.1f} acc={st['acc_toks']/ne:4.1f} "
        f"fail={st['fail_seqs']/ne:4.1f}"
      )

    _cleanup()
    sum_e, st_e = _timed_run(
      model, groups, ("code", "chatgpt"), 16, False, 0, gpu_mem,
    )
    emit(_fmt("Eager(2x16)", sum_e, st_e))

    _cleanup()
    sum_g, st_g = _timed_run(
      model, groups, ("code", "codex", "chatgpt", "dspark"), 32, True, 0,
      gpu_mem,
    )
    emit(_fmt("Graph(4x32)", sum_g, st_g))

    _cleanup()
    sum_c, st_c = _timed_run(
      model, groups, ("code", "chatgpt"), 16, True, 32, gpu_mem,
    )
    emit(_fmt("GraphC32(2x16)", sum_c, st_c))

    ne_g = max(1, st_g["eager_steps"])
    ne_c = max(1, st_c["eager_steps"])
    g27b_ms = (
      st_g["graph27b_ms"] / st_g["graph_steps"]
      if st_g["graph_steps"] >= 20 else ar_g27b_ms
    )
    snap_c = st_c["snap_ms"] / ne_c
    t_base = (
      g27b_ms
      + st_g["draft_ms"] / max(1, st_g["steps"])
      + st_g["commit_ms"] / max(1, st_g["steps"])
    )
    dr_g = st_g["draft_toks"] / ne_g
    dr_c = st_c["draft_toks"] / ne_c
    e27_g = st_g["eager27b_ms"] / ne_g
    e27_c = st_c["eager27b_ms"] / ne_c
    c_eager = max(0.0, (e27_c - g27b_ms + snap_c) / t_base)
    c_verify = max(0.001, (e27_g - e27_c) / max(1.0, dr_g - dr_c) / t_base)
    c_undo = max(
      0.002,
      (st_g["replay_ms"] / max(0.1, st_g["fail_seqs"])) / t_base,
    )
    anchors = {
      "ar_g27b_ms": round(ar_g27b_ms, 3),
      "t_base_ms": round(t_base, 3),
      "c_verify": round(c_verify, 5),
      "c_undo": round(c_undo, 5),
      "c_eager": round(c_eager, 5),
    }
    emit(f"PHYS_ANCHORS: {anchors}")
    payload = {
      "parity_prompts": n_par,
      "eager_2x16": {"summary": sum_e, "stats": st_e},
      "graph_4x32": {"summary": sum_g, "stats": st_g},
      "graph_cap32_2x16": {"summary": sum_c, "stats": st_c},
      "phys_anchors": anchors,
    }
    out_path.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
    )
  finally:
    if log_fp is not None:
      log_fp.close()

main()
