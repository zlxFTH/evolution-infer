import json
import random
from pathlib import Path
from urllib.request import urlretrieve

from transformers import AutoTokenizer

from dp import annotate_turns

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
  # 去掉 copygen_train_contract.jsonl 第 86 条原数据末尾多余的逗号。
  if row["task_id"] == FIX_CONTRACT_ID and row["gold_answer"].endswith(",\n}"):
    row["gold_answer"] = row["gold_answer"][:-3] + "\n}"
  return row

def build_prompt(row, tokenizer, enable_thinking):
  user = f"{row['context']}\n\n{row['instruction']}".strip()
  return tokenizer.apply_chat_template(
    [{"role": "user", "content": user}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=enable_thinking,
  )

def convert(row, tokenizer, cot=None):
  prompt = build_prompt(row, tokenizer, enable_thinking=cot is not None)
  cot_text = cot or ""
  output = row["gold_answer"]
  prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
  cot_ids = (
    tokenizer.encode(cot_text, add_special_tokens=False) if cot_text else []
  )
  output_ids = tokenizer.encode(output, add_special_tokens=False)
  turn = {
    "prompt_ids": prompt_ids, "cot_ids": cot_ids, "output_ids": output_ids,
  }
  annotate_turns([turn])
  return {
    "id": row["task_id"],
    "prompt": prompt,
    "cot": cot_text,
    "output": output,
    "prompt_ids": prompt_ids,
    "cot_ids": cot_ids,
    "output_ids": output_ids + [tokenizer.eos_token_id],
    "copy_cot": turn["copy_cot"],
    "copy_output": turn["copy_output"],
  }

def generate_cots(llm, prompts):
  from vllm import SamplingParams

  sp = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=16384)
  outs = llm.generate(prompts, sp)
  cots = []
  for out in outs:
    text = out.outputs[0].text
    cots.append(
      text.split("</think>", 1)[0] + "</think>\n\n"
      if "</think>" in text else None
    )
  return cots

def main():
  from vllm import LLM

  tokenizer = AutoTokenizer.from_pretrained(MODEL)
  rng = random.Random(0)
  tmp, data = ROOT / "tmp", ROOT / "data"
  tmp.mkdir(exist_ok=True)
  data.mkdir(exist_ok=True)

  train_rows = {}
  cot_jobs = []  # (domain, row_idx, prompt)
  for domain, ratio in COT_RATIO.items():
    for split in ("train", "test"):
      name = f"copygen_{split}_{domain}.jsonl"
      source, target = tmp / name, data / name
      source.unlink(missing_ok=True)
      target.unlink(missing_ok=True)
      urlretrieve(f"{BASE_URL}/{domain}/{split}.jsonl", source)
      rows = [
        fix_row(json.loads(line)) for line in source.open(encoding="utf-8")
      ]
      if split == "test":
        with target.open("w", encoding="utf-8") as out:
          for row in rows:
            example = convert(row, tokenizer)
            print(json.dumps(example, ensure_ascii=False), file=out)
        print(target, flush=True)
      else:
        train_rows[domain] = rows
        for i in sorted(rng.sample(range(len(rows)), round(len(rows) * ratio))):
          prompt = build_prompt(rows[i], tokenizer, enable_thinking=True)
          cot_jobs.append((domain, i, prompt))

  # 四个域要开 CoT 的样本合并为单个批次，交给 vLLM 满并发一次性跑完
  llm = LLM(
    model=MODEL, dtype="bfloat16", max_model_len=24576,
    max_num_seqs=64, max_num_batched_tokens=32768,
    gpu_memory_utilization=0.95, enable_prefix_caching=True,
    enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 0, "video": 0},
  )
  cots = generate_cots(llm, [prompt for _, _, prompt in cot_jobs])
  cot_map = {(domain, i): cot for (domain, i, _), cot in zip(cot_jobs, cots)}

  for domain, rows in train_rows.items():
    target = data / f"copygen_train_{domain}.jsonl"
    with target.open("w", encoding="utf-8") as out:
      for i, row in enumerate(rows):
        example = convert(row, tokenizer, cot_map.get((domain, i)))
        print(json.dumps(example, ensure_ascii=False), file=out)
    print(target, flush=True)

if __name__ == "__main__":
  main()
