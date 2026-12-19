from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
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

def _make_params(gpu_mem, max_branches=4):
  d = params_mod.Params()
  mode = "mix" if max_branches > 0 else "copy_locator+dspark"
  return params_mod.Params(
    runtime=replace(d.runtime, max_tot_tokens=16384),
    scheduler=replace(d.scheduler, max_seqs=16),
    cache=replace(d.cache, gpu_memory_utilization=gpu_mem),
    spec=replace(
      d.spec,
      mode=mode,
      l_ckpt=str(ROOT / "checkpoints/l_locator_rl.pt"),
      r_ckpt=str(ROOT / "checkpoints/r_locator_ft_v2.pt"),
      dspark_ckpt=str(ROOT / "checkpoints/dspark_chat_ft.pt"),
    ),
    mix=d.mix,
  )

def _check_branch2_win_step(model, prompt_toks, gpu_mem):
  diffs = []
  with torch.inference_mode():
    for partial in (False, True):
      # First get true greedy next token t1 from single-step decode.
      _cleanup()
      p0 = _make_params(gpu_mem, max_branches=0)
      model.params = p0
      llm0 = LLM(model, p0)
      try:
        s0 = llm0.gen_seq(prompt_toks, 16)
        llm0.step()  # prefill -> appends t0
        t0 = s0.tokens[-1]
        llm0.drafter.propose = lambda ls, b, t: ({}, {})
        llm0.step()  # decode t0 -> appends t1
        t1 = s0.tokens[-1]
      finally:
        del llm0
        _cleanup()

      alt = [t1, 999] if partial else [t1]
      outs_logits = []
      for use_b2 in (True, False):
        _cleanup()
        p = _make_params(gpu_mem, max_branches=4 if use_b2 else 0)
        model.params = p
        llm = LLM(model, p)
        try:
          s = llm.gen_seq(prompt_toks, 16)
          llm.step()  # prefill -> appends t0
          if use_b2:
            # Force Copy_1 to fail and Branch 2 (alt) to win.
            llm.drafter.propose = lambda ls, b, t: (
              {s.id: [999, 999, 999, 999]}, {}, {s.id: list(alt)},
            )
          else:
            llm.drafter.propose = lambda ls, b, t: ({s.id: [t1]}, {})
          llm.step()  # verify + commit + async copy_gdn/replay
          llm._sync_replay()
          # Next step decode logits (after KV copy-back & GDN update).
          logits = llm.decode_graph.run([s])
          torch.cuda.synchronize()
          outs_logits.append(logits.clone())
          for seq in (s,):
            llm.block_manager.dealloc(seq)
          assert len(llm.block_manager.free_block_ids) == llm.num_kvcache_blocks
        finally:
          del llm
          _cleanup()
      diff = (outs_logits[0] - outs_logits[1]).abs().max().item()
      am0 = outs_logits[0].argmax(-1).item()
      am1 = outs_logits[1].argmax(-1).item()
      assert diff < 0.5 and am0 == am1, (
        f"B2_WIN_FAIL (partial={partial}): diff={diff:.4f}, {am0} vs {am1}"
      )
      diffs.append(diff)
  return max(diffs)

def _check_parity(model, code_items, claude_items, gpu_mem):
  toks = [x[0] for x in code_items[:8]] + [x[0] for x in claude_items[:8]]
  gens = [128] * len(toks)
  outs = []
  for mb in (0, 4):
    _cleanup()
    params = _make_params(gpu_mem, max_branches=mb)
    model.params = params
    llm = LLM(model, params)
    try:
      llm.generate([[1, 2, 3, 4]], [16])
      torch.cuda.synchronize()
      outs.append(llm.generate(toks, gens))
      free_n = len(llm.block_manager.free_block_ids)
      assert free_n == llm.num_kvcache_blocks, (
        f"Block leak (mb={mb}): {free_n} != {llm.num_kvcache_blocks}"
      )
    finally:
      del llm
      _cleanup()

  exact = sum(a == b for a, b in zip(outs[0], outs[1]))
  match_tok = sum(
    sum(x == y for x, y in zip(a, b)) for a, b in zip(outs[0], outs[1])
  )
  tot_tok = sum(len(b) for b in outs[0])
  rate = match_tok / max(1, tot_tok)
  assert exact >= 12 and rate >= 0.85, (
    f"PARITY_FAIL: exact={exact}/{len(toks)}, "
    f"tok_match={match_tok}/{tot_tok} ({rate:.4%})"
  )
  return len(toks), exact, match_tok, tot_tok

def _timed_run(model, groups, domains, limit, gpu_mem):
  _cleanup()
  params = _make_params(gpu_mem, max_branches=4)
  model.params = params
  llm = LLM(model, params)
  orig_prep = llm._prep_branches
  orig_verify = llm._verify
  orig_step = llm.step
  try:
    llm.generate([[1, 2, 3, 4]], [16])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    st = {
      "steps": 0, "branch2_added": 0,
      "branch2_wins": 0, "branch2_full_accept": 0,
    }

    def wrap_step():
      st["steps"] += 1
      return orig_step()

    def wrap_prep(list_seq, alt_extras):
      records, inputs = orig_prep(list_seq, alt_extras)
      st["branch2_added"] += len(records)
      return records, inputs

    def wrap_verify(list_seq, ctx, logits, extras, draft_probs, recs=()):
      out = orig_verify(list_seq, ctx, logits, extras, draft_probs, recs)
      commit_spans, _, _, copy_src, _ = out
      n_main = len(list_seq)
      main_ends = {ctx.gdn.spans[i][1] for i in range(n_main)}
      wins = sum(1 for _, e in commit_spans if e not in main_ends)
      if recs:
        # Count winners whose commit_span starts at a branch2 span (>= n_main).
        b_starts = {ctx.gdn.spans[n_main + j][0] for j in range(len(recs))}
        wins = sum(1 for s, _ in commit_spans if s in b_starts)
        st["branch2_wins"] += wins
      st["branch2_full_accept"] += len(copy_src)
      return out

    llm.step = wrap_step
    llm._prep_branches = wrap_prep
    llm._verify = wrap_verify
    raw = {}
    for dom in domains:
      for mode in ("cot_on", "cot_off"):
        items = groups.get((dom, mode), [])[:limit]
        if items:
          raw[(dom, mode)] = run_group(llm, items, params)
    free_n = len(llm.block_manager.free_block_ids)
    assert free_n == llm.num_kvcache_blocks, (
      f"Block leak after bench: {free_n} != {llm.num_kvcache_blocks}"
    )
    st["peak_mem_mib"] = round(
      torch.cuda.max_memory_allocated() / (1024 ** 2), 1,
    )
    return build_summary(raw), st
  finally:
    llm.step = orig_step
    llm._prep_branches = orig_prep
    llm._verify = orig_verify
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
    win_diff = _check_branch2_win_step(
      model, groups[("code", "cot_on")][0][0], gpu_mem,
    )
    emit(f"B2_WIN_PARITY_OK (copy_gdn + replay_gdn max_diff={win_diff:.4f})")

    n_par, exact_par, m_tok, t_tok = _check_parity(
      model, groups[("code", "cot_on")], groups[("claude", "cot_on")], gpu_mem,
    )
    emit(
      f"PARITY_OK ({exact_par}/{n_par} exact, "
      f"{m_tok}/{t_tok}={100.0*m_tok/t_tok:.2f}% tok match, 0 block leaks)",
    )

    summary, st = _timed_run(
      model, groups, ("code", "claude", "chatgpt"), 16, gpu_mem,
    )
    ov = summary["all"]["Overall"]["output_tok_s"]
    c_on = summary["cot_on"]["copygen/code"]["output_tok_s"]
    c_off = summary["cot_off"]["copygen/code"]["output_tok_s"]
    l_on = summary["cot_on"]["claude"]["output_tok_s"]
    l_off = summary["cot_off"]["claude"]["output_tok_s"]
    g_on = summary["cot_on"]["chatgpt"]["output_tok_s"]
    g_off = summary["cot_off"]["chatgpt"]["output_tok_s"]
    emit(
      f"Mix2Branch(3x16) | overall={ov:6.1f} "
      f"code={c_on:.1f}/{c_off:.1f} claude={l_on:.1f}/{l_off:.1f} "
      f"chatgpt={g_on:.1f}/{g_off:.1f} | "
      f"b2={st['branch2_added']} wins={st['branch2_wins']} "
      f"full={st['branch2_full_accept']} steps={st['steps']} | "
      f"peak={st['peak_mem_mib']} MiB",
    )
    payload = {
      "win_step_logit_diff": win_diff,
      "parity_prompts": n_par,
      "exact_prompts": exact_par,
      "tok_match": m_tok,
      "tok_total": t_tok,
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
