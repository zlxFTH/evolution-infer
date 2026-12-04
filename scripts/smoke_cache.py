import sys
from pathlib import Path
import torch
from tqdm import tqdm # 进度条
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.engine.engine import LLMEngine
from evo_infer.model.load import load_model
from evo_infer.model.qwen import QwenForCausalLM
from evo_infer.params import Params
from scripts.constant_random import case

assert case >= 10
test_case = 10

def reference(model, token_ids, count):
  ids = list(token_ids)
  with torch.inference_mode():
    for _ in range(count):
      positions = torch.arange(len(ids), device="cuda")
      logits = model(positions, torch.tensor(ids, device="cuda"), None)
      ids.append(logits[-1].argmax().item())
  return ids[len(token_ids):]

def check_correct(inputs, outputs_cache_off, outputs_cache_on):
  wa = []
  for i in range(test_case):
    seq_len = inputs[i]["token"].shape[0]
    assert seq_len == len(outputs_cache_off[i]) == len(outputs_cache_on[i])
    if outputs_cache_off[i] != outputs_cache_on[i]:
      wa.append(i)
  if wa:
    print(f"wa on {wa}")
  else:
    print("ac")

def main():
  data_path = ROOT / "data" / "random"
  model_path = ROOT / "model" / "qwen"

  inputs = torch.load(
    data_path / "inputs.pt", map_location="cpu", weights_only=True,
  )

  torch.set_default_dtype(torch.bfloat16)
  with torch.device("cuda"): # 用 with 临时切换到 gpu
    model = QwenForCausalLM()
  load_model(model, model_path)

  max_len = max(inputs[i]["token"].shape[0] for i in range(test_case))
  params = Params(model=model.cfg)
  params.runtime.device = torch.device("cuda")
  params.runtime.max_gen_tokens = max_len
  params.runtime.max_tot_tokens = max_len * 2
  params.model.eos_token_id = -1

  with torch.inference_mode():
    def bench(mode):
      torch.cuda.synchronize()
      beg = time.perf_counter()

      outputs = []
      for i in tqdm(range(test_case), desc=f"Running {mode}"):
        token_ids = inputs[i]["token"].tolist()
        seq_len = len(token_ids)
        if mode == "Cache Off":
          output = reference(model, token_ids, seq_len)
        else:
          output = engine.generate([token_ids], seq_len)[0]
        outputs.append(output)

      torch.cuda.synchronize()
      end = time.perf_counter()
      return outputs, end - beg

    engine = LLMEngine(model, params=params)
    outputs_cache_off, t_off = bench("Cache Off")
    outputs_cache_on, t_on = bench("Cache On")
    check_correct(inputs, outputs_cache_off, outputs_cache_on)

    print(f"Cache off: {t_off:.2f}s")
    print(f"Cache on: {t_on:.2f}s")

if __name__ == "__main__":
  main()
