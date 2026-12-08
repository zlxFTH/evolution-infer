from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

def load_backbone(path, device='cuda'):
  from evo_infer.model.qwen import load_qwen
  from evo_infer.params import Params, Runtime, Scheduler

  params = Params(
    runtime=Runtime(device=device, chunked_gdn=True),
    scheduler=Scheduler(max_num_seqs=1),
  )
  return load_qwen(path, params).requires_grad_(False)

def prefill_hidden(backbone, tokens):
  from evo_infer.cache.cache import PagedCache, single_ctx
  from evo_infer.params import Scheduler

  n = tokens.numel()
  positions = torch.arange(n, device=tokens.device)
  params = backbone.params
  block_size = params.cache.block_size
  pages = (n + block_size - 1) // block_size
  cache = getattr(backbone, "_cache", None)
  if cache is None or cache.num_blocks < pages:
    single_params = replace(params, scheduler=Scheduler(max_num_seqs=1))
    cache = PagedCache(pages, single_params)
    backbone._cache = cache
  cache.reset_gdn(0)
  ctx = single_ctx(n, block_size, tokens.device)
  return backbone.model(positions, tokens, cache, ctx)

def save_checkpoint(model, path):
  tmp = path.with_suffix(".tmp")
  torch.save(model.state_dict(), tmp)
  tmp.replace(path)
  print(f"saved {path}", flush=True)
