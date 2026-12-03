import argparse
import json
from array import array
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from copy_locator import HIDDEN_LAYERS, VERSION_CHOICES
from infer.train_utils import ROOT, load_backbone

class HiddenExtractor:
  def __init__(self, model):
    self.backbone = load_backbone(model)
    self.d_model = getattr(
      getattr(self.backbone, "config", None), "hidden_size", 5120,
    )
    self.states = states = []

    def capture(_layer, _inputs, output):
      hidden = output if torch.is_tensor(output) else output[0]
      states.append(hidden.reshape(-1, hidden.size(-1)))

    for layer in HIDDEN_LAYERS:
      self.backbone.layers[layer].register_forward_hook(capture)

  @torch.no_grad()
  def __call__(self, ids):
    tokens = torch.as_tensor(ids, dtype=torch.long, device="cuda")[None, :]
    try:
      self.backbone(tokens, use_cache=False)
      return tuple(self.states)
    finally:
      self.states.clear()

def token_ids(row):
  turns = row["turns"] if "turns" in row else [row]
  return [
    token for turn in turns for key in ("prompt_ids", "cot_ids", "output_ids")
    for token in turn[key]
  ]

def cache_paths(rows, model, cache):
  weights = [model / "config.json", *sorted(model.glob("*.safetensors"))]
  signature = []
  for file in weights:
    stat = file.stat()
    signature.append(f"{file.name}:{stat.st_size}:{stat.st_mtime_ns}")
  key = sha256(repr((HIDDEN_LAYERS, signature)).encode()).hexdigest()[:16]
  directory = cache / key
  paths = []
  for row in rows:
    digest = sha256(array("I", token_ids(row)[:-1]).tobytes()).hexdigest()
    paths.append(directory / f"{digest}.pt")
  return paths

def cache_features(rows, model, cache):
  paths = cache_paths(rows, model, cache)
  missing = {}
  for row, path in zip(rows, paths):
    if not path.exists():
      missing[path] = row
  print(
    f"features cached={len(paths) - len(missing)} missing={len(missing)}",
    flush=True,
  )
  if not missing:
    return paths

  extractor = HiddenExtractor(model)
  cache.mkdir(parents=True, exist_ok=True)
  paths[0].parent.mkdir(exist_ok=True)
  with TemporaryDirectory(dir=cache) as staging:
    for i, (path, row) in enumerate(missing.items(), start=1):
      states = extractor(token_ids(row)[:-1])
      tmp = Path(staging) / path.name
      torch.save(tuple(hidden.cpu() for hidden in states), tmp)
      del states
      tmp.replace(path)
      if i == 1 or i % 50 == 0 or i == len(missing):
        print(f"features {i}/{len(missing)}", flush=True)
  return paths

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=Path, default=ROOT / "model/qwen")
  parser.add_argument(
    "--data", type=Path, default=ROOT / "data/copygen_train_code.jsonl",
  )
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument(
    "--version", choices=VERSION_CHOICES, default="v2",
    help="Locator version; all versions share the backbone feature cache.",
  )
  args = parser.parse_args()
  print(f"version={args.version} (shared feature cache)", flush=True)
  with args.data.open() as stream:
    rows = list(map(json.loads, stream))
  cache_features(rows, args.model, args.cache)
