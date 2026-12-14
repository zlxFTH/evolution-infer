from contextlib import nullcontext
import json
from pathlib import Path

import torch

ROOT       = Path(__file__).resolve().parents[2]
CACHE_DIR  = ROOT / "cache"
SEED       = 1120
GRAD_CLIP  = 1.0
THRESHOLDS = (
  0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98,
)

def model_device(model):
  return next(model.parameters()).device

def gpu_autocast(device):
  if device.type == "cuda":
    return torch.autocast("cuda", dtype=torch.bfloat16)
  return nullcontext()

def load_jsonl(path):
  with path.open(encoding="utf-8") as stream:
    return list(map(json.loads, stream))

def load_backbone(path, device):
  from evo_infer.model.qwen import load_qwen
  from evo_infer.params import Params, Runtime, Scheduler

  params = Params(
    runtime=Runtime(device=device),
    scheduler=Scheduler(max_seqs=1),
  )
  return load_qwen(path, params).requires_grad_(False)

def prefill_hidden(backbone, tokens):
  from evo_infer.cache.cache import PagedCache, single_ctx

  n          = tokens.numel()
  positions  = torch.arange(n, device=tokens.device)
  params     = backbone.params
  block_size = params.cache.block_size
  pages      = (n + block_size - 1) // block_size
  cache      = getattr(backbone, "_cache", None)

  if cache is None or cache.num_blocks < pages:
    cache           = PagedCache(pages, params)
    backbone._cache = cache

  cache.reset_gdn(0)
  ctx = single_ctx(n, block_size, tokens.device)
  return backbone.model(positions, tokens, cache, ctx)

def save_checkpoint(model, path):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".tmp")
  torch.save(model.state_dict(), tmp)
  tmp.replace(path)
  print(f"saved {path}", flush=True)

def save_report(path, report):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".json.tmp")
  tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  tmp.replace(path)
