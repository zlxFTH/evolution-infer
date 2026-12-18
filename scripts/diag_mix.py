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

def _check_parity(model, items, gpu_mem):
  toks = [x[0] for x in items[:8]]
  gens = [128] * len(toks)
  outs = []
  for serial in (True, False):
    _cleanup()
    params = _make_params(gpu_mem)
    model.params = params
    llm = LLM(model, params)
    draft = llm.drafter.model.draft
    orig_batch = draft.score_trie_batch
    try:
      if serial:
        def serial_batch(
          cache, btables, ctx_lens, l_tok, l_par, l_dep, embed_tok, lm_head,
        ):
          return [
            draft.score_trie(
              cache, bt, cl, toks_i, pars_i, deps_i, embed_tok, lm_head,
            ).tolist()
            for bt, cl, toks_i, pars_i, deps_i in zip(
              btables, ctx_lens, l_tok, l_par, l_dep,
            )
          ]
        draft.score_trie_batch = serial_batch
      llm.generate([[1, 2, 3, 4]], [16])
      torch.cuda.synchronize()
      outs.append(llm.generate(toks, gens))
    finally:
      draft.score_trie_batch = orig_batch
      del llm
      _cleanup()
  assert outs[0] == outs[1], "Parity mismatch between serial and batched Trie!"
  return len(toks)

def _timed_run(model, groups, domains, limit, gpu_mem):
  _cleanup()
  params = _make_params(gpu_mem)
  model.params = params
  llm = LLM(model, params)
  draft = llm.drafter.model.draft
  orig_propose = llm.drafter.propose
  orig_batch = draft.score_trie_batch
  try:
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    st = {
      "steps": 0, "propose_ms": 0.0,
      "trie_calls": 0, "trie_seqs": 0, "trie_ms": 0.0,
    }

    def _sync():
      torch.cuda.synchronize()
      return time.perf_counter()

    def wrap_propose(list_seq, budget, temp):
      t0 = _sync()
      out = orig_propose(list_seq, budget, temp)
      st["propose_ms"] += (_sync() - t0) * 1e3
      st["steps"] += 1
      return out

    def wrap_batch(
      cache, btables, ctx_lens, l_tok, l_par, l_dep, embed_tok, lm_head,
    ):
      t0 = _sync()
      out = orig_batch(
        cache, btables, ctx_lens, l_tok, l_par, l_dep, embed_tok, lm_head,
      )
      st["trie_ms"] += (_sync() - t0) * 1e3
      st["trie_calls"] += 1
      st["trie_seqs"] += len(l_tok)
      return out

    llm.drafter.propose = wrap_propose
    draft.score_trie_batch = wrap_batch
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
    draft.score_trie_batch = orig_batch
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
    n_par = _check_parity(model, groups[("code", "cot_on")], gpu_mem)
    emit(f"MIX_PARITY_OK ({n_par} prompts identical serial vs batched Trie)")

    summary, st = _timed_run(model, groups, ("code", "chatgpt"), 16, gpu_mem)
    ov = summary["all"]["Overall"]["output_tok_s"]
    tc = max(1, st["trie_calls"])
    emit(
      f"Mix(2x16) | overall={ov:6.1f} | steps={st['steps']} "
      f"propose={st['propose_ms']/max(1, st['steps']):5.2f}ms | "
      f"trie_calls={st['trie_calls']} avg_seqs={st['trie_seqs']/tc:4.1f} "
      f"trie={st['trie_ms']/tc:5.2f}ms/call | peak={st['peak_mem_mib']} MiB",
    )
    payload = {
      "parity_prompts": n_par,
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
