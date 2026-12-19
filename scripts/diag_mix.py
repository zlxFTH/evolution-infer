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
  DATASET_DIR, build_summary, load_test_groups,
)

def _cleanup():
  gc.collect()
  torch.cuda.empty_cache()

def _make_params(gpu_mem):
  d = params_mod.Params()
  return params_mod.Params(
    runtime=replace(d.runtime, max_tot_tokens=16384),
    scheduler=replace(d.scheduler, max_seqs=16),
    cache=replace(d.cache, gpu_memory_utilization=gpu_mem),
    spec=replace(
      d.spec,
      mode="mix",
      l_ckpt=str(ROOT / "checkpoints/l_locator_rl.pt"),
      r_ckpt=str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
      dspark_ckpt=str(ROOT / "checkpoints/dspark_chat_ft.pt"),
    ),
  )

def _check_prob_parity(llm):
  draft = llm.drafter.model.draft
  cache = llm.drafter.d_cache
  embed_tok = llm.drafter.embed_tokens
  lm_head = llm.drafter.lm_head
  bt, cl = [[0], [0]], [4, 4]
  last_ids = [1, 2]
  cand_tok = [
    [[10 + r + k for k in range(8)] for r in range(4)],
    [[100 + r + k for k in range(8)] for r in range(4)],
  ]
  ref_tok, ref_conf, ref_cp, _ = draft.draft_score(
    cache, bt, cl, last_ids, cand_tok, embed_tok, lm_head, 0.0,
  )
  got_tok, got_conf, got_cp, _ = llm.drafter.draft_graph.run(
    bt, cl, last_ids, cand_tok,
  )
  assert got_tok == ref_tok, f"DSpark tok mismatch: {got_tok} != {ref_tok}"
  ds_diff = max(
    abs(a - b)
    for r1, r2 in zip(ref_conf, got_conf)
    for a, b in zip(r1, r2)
  )
  cp_diff = max(
    abs(a - b)
    for s1, s2 in zip(ref_cp, got_cp)
    for r1, r2 in zip(s1, s2)
    for a, b in zip(r1, r2)
  )
  diff = max(ds_diff, cp_diff)
  assert diff < 5e-3, f"Prob parity diff={diff:.6f} >= 5e-3"
  return diff

def _check_parity(model, items, gpu_mem):
  toks = [x[0] for x in items[:8]]
  gens = [128] * len(toks)
  outs = []
  prob_diff = 0.0
  for eager in (True, False):
    _cleanup()
    params = _make_params(gpu_mem)
    model.params = params
    llm = LLM(model, params)
    try:
      if eager:
        llm.drafter.draft_graph = None
      else:
        prob_diff = _check_prob_parity(llm)
      llm.generate([[1, 2, 3, 4]], [16])
      torch.cuda.synchronize()
      outs.append(llm.generate(toks, gens))
    finally:
      del llm
      _cleanup()
  assert outs[0] == outs[1], (
    "Parity mismatch between eager and DraftGraphRunner(score_cands=True)!"
  )
  return len(toks), prob_diff

def _timed_run(model, groups, domains, limit, gpu_mem):
  from evo_infer.r_locator import RSession

  _cleanup()
  params = _make_params(gpu_mem)
  model.params = params
  llm = LLM(model, params)
  dgraph = llm.drafter.draft_graph
  orig_propose = llm.drafter.propose
  orig_draft = dgraph.run if dgraph is not None else None
  orig_rloc = RSession.locate
  try:
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    st = {
      "steps": 0, "propose_ms": 0.0,
      "draft_calls": 0, "draft_ms": 0.0,
      "r_calls": 0, "copy_wins": 0,
    }

    def _sync():
      torch.cuda.synchronize()
      return time.perf_counter()

    def wrap_propose(list_seq, budget, temp):
      t0 = _sync()
      out = orig_propose(list_seq, budget, temp)
      st["propose_ms"] += (_sync() - t0) * 1e3
      st["steps"] += 1
      st["copy_wins"] += sum(1 for v in out[0].values() if len(v) > 8)
      return out

    def wrap_draft(btables, ctx_lens, last_ids, cand_tok=None):
      t0 = _sync()
      out = orig_draft(btables, ctx_lens, last_ids, cand_tok)
      st["draft_ms"] += (_sync() - t0) * 1e3
      st["draft_calls"] += 1
      return out

    def wrap_rloc(self, l_idx, max_len):
      st["r_calls"] += 1
      return orig_rloc(self, l_idx, max_len)

    llm.drafter.propose = wrap_propose
    if dgraph is not None:
      dgraph.run = wrap_draft
    RSession.locate = wrap_rloc
    raw = {}
    for dom in domains:
      for mode in ("cot_on", "cot_off"):
        items = groups.get((dom, mode), [])[:limit]
        if items:
          raw[(dom, mode)] = run_group(llm, items, params)
    st["peak_mem_mib"] = round(
      torch.cuda.max_memory_allocated() / (1024 ** 2), 1,
    )
    return build_summary(raw), st
  finally:
    llm.drafter.propose = orig_propose
    if dgraph is not None:
      dgraph.run = orig_draft
    RSession.locate = orig_rloc
    del llm
    _cleanup()

def main():
  model = globals()["MODEL"]
  job = globals()["JOB"]
  gpu_mem = job.get("gpu_memory_utilization", 0.90)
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
    n_par, prob_diff = _check_parity(
      model, groups[("code", "cot_on")], gpu_mem,
    )
    emit(
      f"MIX_PARITY_OK ({n_par} prompts identical eager vs DraftGraphRunner, "
      f"prob_diff={prob_diff:.2e})",
    )

    summary, st = _timed_run(model, groups, ("code", "claude"), 16, gpu_mem)
    ov = summary["all"]["Overall"]["output_tok_s"]
    c_on = summary["cot_on"]["copygen/code"]["output_tok_s"]
    c_off = summary["cot_off"]["copygen/code"]["output_tok_s"]
    l_on = summary["cot_on"]["claude"]["output_tok_s"]
    l_off = summary["cot_off"]["claude"]["output_tok_s"]
    dc = max(1, st["draft_calls"])
    emit(
      f"MixV3(2x16) | overall={ov:6.1f} "
      f"code={c_on:.1f}/{c_off:.1f} claude={l_on:.1f}/{l_off:.1f} | "
      f"steps={st['steps']} "
      f"propose={st['propose_ms']/max(1, st['steps']):5.2f}ms "
      f"draft={st['draft_ms']/dc:5.2f}ms/call r_calls={st['r_calls']} "
      f"copy_wins={st['copy_wins']} | peak={st['peak_mem_mib']} MiB",
    )
    payload = {
      "parity_prompts": n_par,
      "prob_diff": prob_diff,
      "summary": summary,
      "stats": st,
    }
    out_path.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
    )
  finally:
    if log_fp is not None:
      log_fp.close()

main()
