from collections import Counter
import random

import torch
from torch.utils.data import Dataset

from .common import gpu_autocast, model_device
from .features import load_cached, load_hidden
from .ops import encode_features

class LocatorDataset(Dataset):
  def __init__(self, items, make_item, seed):
    self.items     = items
    self.make_item = make_item
    self.seed      = seed

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, source = self.items[idx]
    rng         = random.Random(self.seed + idx)
    item        = self.make_item(row, rng)
    if item is None:
      return None

    last = max(t for t, _, _ in item["labels"])
    if not callable(source):
      hidden = load_cached(source, mmap=True)
      source = tuple(h[:last].clone() for h in hidden)
    item["hidden_source"] = source
    return item

def encode_inputs(locator, source, tokens, labels):
  dev    = model_device(locator)
  last   = max(t for t, _, _ in labels)
  hidden = load_hidden(source, tokens[:last])
  q_idx  = [t - 1 for t, _, _ in labels]
  with gpu_autocast(dev):
    x = encode_features(locator.src_encoder, [
      h[:last].to(dev, non_blocking=True) for h in hidden
    ])
    q = encode_features(locator.query_encoder, [
      h[q_idx].to(dev, non_blocking=True) for h in hidden
    ])
  return x, q

def backward_chunks(x, q, labels, n, batch_size, loss_fn):
  totals = Counter()
  if not labels:
    return totals

  # 分块反传后再把累积梯度合回 x / q，避免重复跑编码器
  split   = len(labels) > batch_size
  feats   = x.detach().requires_grad_() if split else x
  queries = q.detach().requires_grad_(q.requires_grad) if split else q
  denom   = max(n, 1)

  for i in range(0, len(labels), batch_size):
    sl = slice(i, i + batch_size)
    with gpu_autocast(x.device):
      scaled = {
        k: v / denom
        for k, v in loss_fn(feats, labels[sl], queries[sl], sl).items()
      }
      total = sum(scaled.values())
    if not total.requires_grad:
      continue
    total.backward()
    totals.update({k: v.detach() for k, v in scaled.items()})

  if split and feats.grad is not None:
    if queries.grad is not None:
      torch.autograd.backward((x, q), (feats.grad, queries.grad))
    else:
      x.backward(feats.grad)
  return totals
