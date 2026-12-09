import random

import torch
from torch.utils.data import Dataset

from .common import SEED, load_jsonl
from .features import attach_cache, load_hidden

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
      source = tuple(h[:last].clone() for h in load_hidden(source))
    item["hidden_source"] = source
    return item

def prepare_splits(args):
  assert args.patience > 0, "--patience must be positive"
  torch.manual_seed(SEED)

  rows = load_jsonl(args.data, args.limit)
  assert rows, "training set must be nonempty"
  val_rows = load_jsonl(args.validation_data) if args.validation_data else []
  print(f"rows={len(rows)} val={len(val_rows)}", flush=True)

  (train, val), d_model = attach_cache((rows, val_rows), args.model, args.cache)
  return train, val, d_model
