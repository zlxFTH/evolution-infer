"""evo_infer vs vLLM 数值一致性诊断（区分 bug 与 BF16 舍入噪声）。

显存只放得下一个 27B，按阶段分别跑，最后出报告：
  python scripts/diag_numerics.py --phase vllm
  python scripts/diag_numerics.py --phase evo
  python scripts/diag_numerics.py --phase hf      # 可选，第三方参照
  python scripts/diag_numerics.py --phase report

样本取数据集里 temperature = 0 的条目（参考输出本身就是 vLLM 贪心结果）。
- forced：强制喂同一条 prompt + 参考输出，逐位置比 log-prob，
  看分歧是否只发生在 top1 / top2 几乎打平的位置；
- free：自由贪心 FREE_LEN 步，比各自 batched vs alone 的噪声底和交叉分叉。
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch

MODEL = str(ROOT / "model/qwen")
DATASET_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "results/diag"
FOLDERS = ("copygen", "codex", "claude", "chatgpt", "dspark")
TOPK = 8
MAX_PROMPT = 3072
FORCED_LEN = 1024
FREE_LEN = 512
BUCKET = 256
CONFIDENT = 0.5

def load_samples(per_group):
  groups = {}
  for folder in FOLDERS:
    with (DATASET_DIR / folder / "test.jsonl").open(encoding="utf-8") as f:
      for line in f:
        row = json.loads(line)
        gen = row["cot_ids"] + row["output_ids"]
        if row["temperature"] != 0.0 or len(row["prompt_ids"]) > MAX_PROMPT:
          continue
        if len(gen) < BUCKET:
          continue
        items = groups.setdefault((row["domain"], row["thinking"]), [])
        if len(items) < per_group:
          items.append((row["prompt_ids"], gen[:FORCED_LEN]))
  return [s for key in sorted(groups) for s in groups[key]]

def _lp_chunk(logits, refs):
  lp = torch.log_softmax(logits.float(), dim=-1)
  top_lp, top_ids = lp.topk(TOPK, dim=-1)
  ref = torch.as_tensor(refs, device=lp.device)
  ref_lp = lp.gather(1, ref[:, None]).squeeze(1)
  return {"top_ids": top_ids.cpu(), "top_lp": top_lp.cpu(),
          "ref_lp": ref_lp.cpu()}

def lp_stats(logits, refs, chunk=512):
  parts = [
    _lp_chunk(logits[i : i + chunk], refs[i : i + chunk])
    for i in range(0, len(refs), chunk)
  ]
  return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

def run_vllm(samples):
  from vllm import LLM, SamplingParams

  llm = LLM(
    model=MODEL, dtype="bfloat16", max_model_len=16384, max_num_seqs=16,
    max_num_batched_tokens=4096, gpu_memory_utilization=0.9,
    enable_prefix_caching=False, enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )
  forced_sp = SamplingParams(
    temperature=0.0, max_tokens=1, prompt_logprobs=TOPK,
  )
  free_sp = SamplingParams(
    temperature=0.0, max_tokens=FREE_LEN, ignore_eos=True,
  )

  def unpack(out, plen, gen):
    ids, lps, ref = [], [], []
    for j, tok in enumerate(gen):
      d = out.prompt_logprobs[plen + j]
      top = sorted(d.items(), key=lambda kv: kv[1].rank)[:TOPK]
      ids.append([t for t, _ in top])
      lps.append([x.logprob for _, x in top])
      ref.append(d[tok].logprob)
    return {"top_ids": torch.tensor(ids), "top_lp": torch.tensor(lps),
            "ref_lp": torch.tensor(ref)}

  def forced(batch):
    outs = llm.generate(
      [{"prompt_token_ids": p + g} for p, g in batch], forced_sp,
      use_tqdm=False,
    )
    return [unpack(o, len(p), g) for o, (p, g) in zip(outs, batch)]

  def free(batch):
    outs = llm.generate(
      [{"prompt_token_ids": p} for p, _ in batch], free_sp, use_tqdm=False,
    )
    return [list(o.outputs[0].token_ids) for o in outs]

  return {
    "forced_batched": forced(samples),
    "forced_alone": [r for s in samples for r in forced([s])],
    "free_batched": free(samples),
    "free_alone": [r for s in samples for r in free([s])],
  }

def run_evo(samples):
  from evo_infer.engine.context import ForwardContext
  from evo_infer.engine.llm import LLM
  from evo_infer.engine.sequence import SequenceStatus
  from evo_infer.model.qwen import load_qwen
  from evo_infer.params import Params

  base   = Params()
  params = replace(base, model=replace(base.model, eos_token_id=-1))
  llm    = LLM(load_qwen(MODEL, params), params)

  @torch.inference_mode()
  def forced_prefill(p, g):
    seq = llm.gen_seq(p + g, 1)
    list_seq, is_prefill = llm.scheduler.schedule()
    assert is_prefill and list_seq == [seq]
    ctx = ForwardContext.build(list_seq, params, True, False)
    logits, _, _ = llm.model(ctx, llm.cache, last_only=False)
    seq.status = SequenceStatus.DONE
    llm.scheduler.upd_status(list_seq)
    return lp_stats(logits[len(p) - 1 : len(p) - 1 + len(g)], g)

  @torch.inference_mode()
  def forced_decode(batch):
    seqs = [llm.gen_seq(p, len(g)) for p, g in batch]
    refs = {s.id: g for s, (_, g) in zip(seqs, batch)}
    rows = {s.id: [] for s in seqs}
    while any(s.status is not SequenceStatus.DONE for s in seqs):
      list_seq, is_prefill = llm.scheduler.schedule()
      if is_prefill:
        ctx = ForwardContext.build(list_seq, params, True, False)
        logits, _, _ = llm.model(ctx, llm.cache, last_only=True)
      else:
        logits = llm.decode_graph.run(list_seq)
      toks = [refs[s.id][s.num_gen_tokens] for s in list_seq]
      st   = _lp_chunk(logits, toks)
      for i, seq in enumerate(list_seq):
        rows[seq.id].append({k: v[i] for k, v in st.items()})
        seq.num_cached_tokens    = seq.num_tokens
        seq.num_scheduled_tokens = 0
        seq.tokens.append(toks[i])
      llm.scheduler.upd_status(list_seq)
    return [
      {k: torch.stack([r[k] for r in rows[s.id]]) for k in rows[s.id][0]}
      for s in seqs
    ]

  def free(batch):
    return llm.generate([p for p, _ in batch], [FREE_LEN] * len(batch))

  return {
    "forced_prefill": [forced_prefill(p, g) for p, g in samples],
    "forced_decode": forced_decode(samples),
    "free_batched": free(samples),
    "free_alone": [r for s in samples for r in free([s])],
  }

@torch.inference_mode()
def run_hf(samples):
  from transformers import Qwen3_5ForConditionalGeneration

  model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda",
  ).eval()
  res = []
  for p, g in samples:
    ids = torch.tensor([p + g], device="cuda")
    out = model(input_ids=ids, use_cache=False, logits_to_keep=len(g) + 1)
    res.append(lp_stats(out.logits[0, :-1], g))
  return {"forced_alone": res}

def first_div(a, b):
  pairs = enumerate(zip(a, b))
  return next((i for i, (x, y) in pairs if x != y), min(len(a), len(b)))

def free_report(name, xs, ys):
  divs = sorted(first_div(a, b) for a, b in zip(xs, ys))
  full = min(FREE_LEN, min(len(y) for y in ys))
  same = sum(d >= full for d in divs)
  print(
    f"{name:34s} identical {same:3d}/{len(divs)}  "
    f"median_div {divs[len(divs) // 2]:4d}  first_divs {divs[:6]}",
  )

def _cat(rs):
  return {k: torch.cat([r[k] for r in rs]) for k in rs[0]}

def forced_report(name, xs, ys, samples):
  a, b = _cat(xs), _cat(ys)
  pos  = torch.cat([torch.arange(len(g)) for _, g in samples])
  sid  = torch.cat([torch.full((len(g),), i) for i, (_, g) in
                    enumerate(samples)])
  flip = a["top_ids"][:, 0] != b["top_ids"][:, 0]
  d    = (a["ref_lp"] - b["ref_lp"]).abs()
  m_a  = a["top_lp"][:, 0] - a["top_lp"][:, 1]
  m_b  = b["top_lp"][:, 0] - b["top_lp"][:, 1]
  marg = torch.maximum(m_a, m_b)[flip]
  bad  = int((marg > CONFIDENT).sum())
  print(
    f"{name:34s} pos {len(d):6d}  flips {int(flip.sum()):4d} "
    f"({flip.float().mean() * 100:.2f}%)  |dlp| mean {d.mean():.4f} "
    f"p99 {d.quantile(0.99):.4f} max {d.max():.3f}  "
    f"flip_margin max {marg.max() if len(marg) else 0:.3f}  "
    f"confident_flips(>{CONFIDENT}) {bad}",
  )
  drift = [
    f"{d[pos // BUCKET == k].mean():.4f}"
    for k in range(int(pos.max()) // BUCKET + 1)
  ]
  print(f"{'':34s} |dlp| by {BUCKET}-pos bucket: {drift}")
  worst = torch.argsort(torch.where(flip, torch.maximum(m_a, m_b), -1.0),
                        descending=True)[:3]
  for i in worst.tolist():
    if flip[i]:
      print(
        f"{'':34s} flip sample {int(sid[i])} pos {int(pos[i])} "
        f"margin_a {m_a[i]:.3f} margin_b {m_b[i]:.3f}",
      )

def agree_report(name, xs, samples):
  a   = _cat(xs)
  ref = torch.cat([torch.tensor(g) for _, g in samples])
  ok  = (a["top_ids"][:, 0] == ref).float().mean() * 100
  print(f"{name:34s} top1 == dataset vLLM greedy token: {ok:.2f}%")

def _load(name):
  path = OUT_DIR / f"{name}.pt"
  return torch.load(path) if path.is_file() else None

def report(samples):
  v, e, h = _load("vllm"), _load("evo"), _load("hf")
  ref = [g[:FREE_LEN] for _, g in samples]
  print(f"samples {len(samples)}\n\n=== free-run greedy first divergence ===")
  free_report("vllm batched vs vllm alone", v["free_batched"],
              v["free_alone"])
  free_report("evo  batched vs evo  alone", e["free_batched"],
              e["free_alone"])
  free_report("evo  batched vs vllm batched", e["free_batched"],
              v["free_batched"])
  free_report("evo  alone   vs vllm alone", e["free_alone"], v["free_alone"])
  free_report("vllm batched vs dataset", v["free_batched"], ref)
  free_report("evo  batched vs dataset", e["free_batched"], ref)

  print("\n=== teacher-forced log-prob ===")
  pairs = [
    ("vllm batched vs vllm alone", v["forced_batched"], v["forced_alone"]),
    ("evo  prefill vs evo  decode", e["forced_prefill"], e["forced_decode"]),
    ("evo  prefill vs vllm batched", e["forced_prefill"],
     v["forced_batched"]),
    ("evo  decode  vs vllm batched", e["forced_decode"],
     v["forced_batched"]),
  ]
  if h is not None:
    pairs += [
      ("hf          vs vllm batched", h["forced_alone"], v["forced_batched"]),
      ("hf          vs evo  prefill", h["forced_alone"], e["forced_prefill"]),
    ]
  for name, xs, ys in pairs:
    forced_report(name, xs, ys, samples)
  print()
  agree_report("vllm batched", v["forced_batched"], samples)
  agree_report("evo  prefill", e["forced_prefill"], samples)
  agree_report("evo  decode", e["forced_decode"], samples)
  if h is not None:
    agree_report("hf", h["forced_alone"], samples)

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--phase", required=True, choices=("vllm", "evo", "hf", "report"),
  )
  parser.add_argument("--per-group", type=int, default=2)
  args = parser.parse_args()

  samples = load_samples(args.per_group)
  if args.phase == "report":
    report(samples)
    return
  run = {"vllm": run_vllm, "evo": run_evo, "hf": run_hf}[args.phase]
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  torch.save(run(samples), OUT_DIR / f"{args.phase}.pt")
  print(f"saved {OUT_DIR / f'{args.phase}.pt'} ({len(samples)} samples)")

if __name__ == "__main__":
  main()
