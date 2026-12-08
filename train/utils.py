from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

def load_backbone(path, device='cuda'):
  from evo_infer.model.qwen import Qwen
  from evo_infer.params import Params, Runtime

  params = Params(runtime=Runtime(device=device, chunked_gdn=True))
  return Qwen.from_pretrained(path, params).requires_grad_(False)

def save_checkpoint(model, path):
  tmp = path.with_suffix(".tmp")
  torch.save(model.state_dict(), tmp)
  tmp.replace(path)
  print(f"saved {path}", flush=True)
