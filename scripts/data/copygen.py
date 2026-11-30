import json
import random
from pathlib import Path
from urllib.request import urlretrieve

from transformers import AutoTokenizer

from dp import mark_interval

ROOT = Path(__file__).resolve().parents[2]
MODEL = str(ROOT / "model/qwen")
BASE_URL = "https://raw.githubusercontent.com/mbzuai-nlp/CopyGen/main/data"
COT_RATIO = {
  "code": 1 / 3, "contract": 1 / 3, "literature": 1 / 3,
  "random_sequence": 1 / 6,
}
FIX_CONTRACT_ID = (
  "legal_clause.train.0000723125-25-000028.ex1034-"
  "amendedandrestatedp.htm.article_17.bundle_5"
)

def fix_row(row):
  # 修复训练集第 86 条合同末尾的多余逗号。
  if row["task_id"] == FIX_CONTRACT_ID and row["gold_answer"].endswith(",\n}"):
    row["gold_answer"] = row["gold_answer"][:-3] + "\n}"
  return row

def build_prompt(row, tok, think=True):
  s = f"{row['context']}\n\n{row['instruction']}".strip()
  return tok.apply_chat_template(
    [{"role": "user", "content": s}], tokenize=False,
    add_generation_prompt=True, enable_thinking=think,
  )

def convert(row, tok, cot=None):
  ex = {
    "id": row["task_id"],
    "prompt": build_prompt(row, tok, cot is not None),
    "cot": cot or "",
    "output": row["gold_answer"],
  }
  for k in ("prompt", "cot", "output"):
    s = ex[k]
    ex[f"{k}_ids"] = (
      tok.encode(s, add_special_tokens=False) if k != "cot" or s else []
    )
  # 先标区间，EOS 不参与匹配。
  mark_interval([ex])
  ex["output_ids"] = ex["output_ids"] + [tok.eos_token_id]
  return ex

def generate_cots(llm, prompts):
  from vllm import SamplingParams

  sp = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=16384)
  cots = []
  for out in llm.generate(prompts, sp):
    s, end, _ = out.outputs[0].text.partition("</think>")
    cots.append(s + end + "\n\n" if end else None)
  return cots

def write_rows(p, exs):
  with p.open("w", encoding="utf-8") as f:
    for ex in exs:
      print(json.dumps(ex, ensure_ascii=False), file=f)
  print(p, flush=True)

def main():
  from vllm import LLM

  tok = AutoTokenizer.from_pretrained(MODEL)
  rng = random.Random(0)
  tmp, data = ROOT / "tmp", ROOT / "data"
  tmp.mkdir(exist_ok=True)
  data.mkdir(exist_ok=True)

  train = {}
  jobs = []  # (域, 行号, prompt)
  for dom, ratio in COT_RATIO.items():
    for split in ("train", "test"):
      name = f"copygen_{split}_{dom}.jsonl"
      src, dst = tmp / name, data / name
      src.unlink(missing_ok=True)
      dst.unlink(missing_ok=True)
      urlretrieve(f"{BASE_URL}/{dom}/{split}.jsonl", src)
      with src.open(encoding="utf-8") as f:
        rows = [fix_row(json.loads(s)) for s in f]
      if split == "test":
        write_rows(dst, (convert(row, tok) for row in rows))
      else:
        train[dom] = rows
        n = len(rows)
        for i in sorted(rng.sample(range(n), round(n * ratio))):
          jobs.append((dom, i, build_prompt(rows[i], tok)))

  # 四个域的 CoT 合成一个 vLLM 批次。
  llm = LLM(
    model=MODEL, dtype="bfloat16", max_model_len=24576,
    max_num_seqs=64, max_num_batched_tokens=32768,
    gpu_memory_utilization=0.95, enable_prefix_caching=True,
    enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )
  cots = generate_cots(llm, [p for _, _, p in jobs])
  cot_map = {(dom, i): cot for (dom, i, _), cot in zip(jobs, cots)}
  for dom, rows in train.items():
    write_rows(data / f"copygen_train_{dom}.jsonl", (
      convert(row, tok, cot_map.get((dom, i))) for i, row in enumerate(rows)
    ))

if __name__ == "__main__":
  main()
