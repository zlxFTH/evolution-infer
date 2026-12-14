from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch

from .common import load_backbone, prefill_hidden

PREFETCH_WORKERS = 4
PREFETCH_FACTOR  = 2

class HiddenExtractor:
  def __init__(self, model):
    self.backbone = load_backbone(model, device="cuda")

  @torch.inference_mode()
  def __call__(self, ids):
    tokens = torch.as_tensor(ids, dtype=torch.long, device="cuda")
    _, selected = prefill_hidden(self.backbone, tokens)
    return selected

def load_cached(source, mmap):
  if isinstance(source, (tuple, list)):
    return source
  return torch.load(source, map_location="cpu", weights_only=True, mmap=mmap)

def load_hidden(source, ids):
  return source(ids) if callable(source) else load_cached(source, mmap=True)

def prefetch_items(items):
  it    = iter(items)
  limit = PREFETCH_WORKERS * PREFETCH_FACTOR
  queue = deque()

  def enqueue(pool):
    pair = next(it, None)
    if pair is None:
      return False
    row, source = pair
    if isinstance(source, (str, Path)):
      source = pool.submit(load_cached, source, mmap=False)
    queue.append((row, source))
    return True

  with ThreadPoolExecutor(max_workers=PREFETCH_WORKERS) as pool:
    for _ in range(limit):
      if not enqueue(pool):
        break
    try:
      while queue:
        row, value = queue.popleft()
        enqueue(pool)
        yield row, value.result() if isinstance(value, Future) else value
    finally:
      for _, value in queue:
        if isinstance(value, Future):
          value.cancel()
