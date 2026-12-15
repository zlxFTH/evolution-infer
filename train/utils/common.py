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
  from evo_infer.cache.cache import PagedCache
  from evo_infer.engine.context import ForwardContext
  from evo_infer.engine.sequence import Sequence

  params                   = backbone.params
  block_size               = params.cache.block_size
  pages                    = (len(tokens) + block_size - 1) // block_size
  seq                      = Sequence(tokens, 0)
  seq.gdn                  = 0
  seq.block_table          = list(range(pages))
  seq.num_scheduled_tokens = seq.num_tokens
  ctx = ForwardContext.build(
    [seq], params, is_prefill=True, need_selected_hidden=True,
  )
  cache = getattr(backbone, "_cache", None)

  if cache is None or cache.num_blocks < pages:
    cache           = PagedCache(pages, params)
    backbone._cache = cache

  cache.reset_gdn(0)
  return backbone.model(ctx, cache)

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
