from concurrent.futures import ThreadPoolExecutor
from glob import glob
import os

from safetensors import safe_open
import torch

LOAD_WORKERS = 4

def load_model(model, path):
  files = sorted(glob(os.path.join(path, "*.safetensors")))
  assert files

  params = dict(model.named_parameters())

  def load_file(file):
    names = []
    with torch.no_grad(), safe_open(file, framework="pt", device="cpu") as f:
      for name in f.keys():
        if name.startswith(("model.visual.", "mtp.")):
          continue
        para_name = name.replace("model.language_model.", "model.", 1)
        param = params[para_name]
        tensor = f.get_tensor(name)
        assert param.shape == tensor.shape
        param.copy_(tensor)
        names.append(para_name)
    return names

  loaded = set()
  workers = min(LOAD_WORKERS, len(files))
  with ThreadPoolExecutor(max_workers=workers) as pool:
    for names in pool.map(load_file, files):
      for para_name in names:
        assert para_name not in loaded
        loaded.add(para_name)

  assert loaded == params.keys()
