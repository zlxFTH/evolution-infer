from pathlib import Path

import torch

from .model.qwen import QwenForCausalLM

ROOT = Path(__file__).resolve().parents[1]

def load_backbone(path, device='cuda'):
  return QwenForCausalLM.from_pretrained(
    path, device=device, chunked_gdn=True,
  ).requires_grad_(False)

def save_checkpoint(model, path):
  tmp = path.with_suffix(".tmp")
  torch.save(model.state_dict(), tmp)
  tmp.replace(path)
  print(f"saved {path}", flush=True)
