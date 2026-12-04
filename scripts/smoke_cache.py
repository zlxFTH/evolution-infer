import sys
from pathlib import Path
import torch
from tqdm import tqdm # 进度条
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.cache.cache import Cache
from evo_infer.model.load import load_model
from evo_infer.model.qwen import QwenForCausalLM
from scripts.constant_random import case

assert case >= 10
test_case = 10

# 随机 token 序列，无语义，top12 容易打平，长自回归容易分叉
max_error = 0.1 # max_diff 0.0491299033164978

def check_correct(inputs, outputs_cache_off, outputs_cache_on):
  max_diff = 0
  pass_ = True
  wa = []
  for i in range(test_case):
    seq_len = inputs[i]["token"].shape[0]
    assert seq_len == len(outputs_cache_off[i]) == len(outputs_cache_on[i])

    same = True
    for j in range(seq_len):
      assert (
        inputs[i]["id"] == outputs_cache_off[i][j]["id"]
        == outputs_cache_on[i][j]["id"]
      )

      out_off = outputs_cache_off[i][j]["logits"]
      out_on  = outputs_cache_on[i][j]["logits"]

      if same:
        p_off = torch.softmax(out_off.float(), dim=-1)
        p_on  = torch.softmax(out_on.float(), dim=-1)

        diff = (p_off - p_on).abs().max()
        max_diff = max(max_diff, diff.item())
        ok = (diff <= max_error).item()
        if not ok:
          wa.append((i, j))
          pass_ = False
      same = same and (out_off.argmax() == out_on.argmax()).item()

  if pass_:
    print(f"ac")
  else:
    print(f"wa on {wa}")
  print(f"max_diff {max_diff}")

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

  with torch.inference_mode():
    def bench(mode: str, cache: Cache | None):
      torch.cuda.synchronize()
      beg = time.perf_counter()

      outputs = []
      for i in tqdm(range(test_case), desc=f"Running {mode}"):
        input_ids = inputs[i]["token"].cuda()
        seq_len = inputs[i]["token"].shape[0]
        positions = torch.arange(seq_len, dtype=torch.long, device="cuda")

        output_seq = []
        for j in range(seq_len):
          logits = model(positions, input_ids, cache)
          if cache is not None and j == 0:
            cache.is_prefill = False

          output_seq.append({
            "id": i,
            "step": j,
            "logits": logits[-1].cpu()
          })

          next_id = logits[-1].argmax().unsqueeze(0)
          if cache is None:
            positions = torch.cat((
              positions, positions.new_tensor([seq_len + j]),
            ))
            input_ids = torch.cat((input_ids, next_id))
          else:
            positions = positions.new_tensor([cache.seq_len])
            input_ids = next_id
        outputs.append(output_seq)

        if cache is not None:
          cache.reset()

      torch.cuda.synchronize()
      end = time.perf_counter()
      return outputs, end - beg

    max_len = max(inputs[i]["token"].shape[0] for i in range(test_case)) * 2
    cache = Cache(max_len)
    outputs_cache_off, t_off = bench("Cache Off", None)
    outputs_cache_on , t_on  = bench("Cache On", cache)
    check_correct(inputs, outputs_cache_off, outputs_cache_on)

    print(f"Cache off: {t_off:.2f}s")
    print(f"Cache on: {t_on:.2f}s")

if __name__ == "__main__":
  main()
