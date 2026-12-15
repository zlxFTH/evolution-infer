from concurrent.futures import ThreadPoolExecutor
from glob import glob
import os

from safetensors import safe_open
import torch

LOAD_WORKERS = 4

def _build_targets(model):
  m      = model.params.model
  params = dict(model.named_parameters())
  q_dim  = m.num_heads * m.head_dim * 2
  kv_dim = m.num_kv_heads * m.head_dim
  inter  = m.intermediate_size
  hv     = m.num_linear_v_heads

  targets = {}
  packed  = set()
  for i in range(m.num_layers):
    pfx    = f"model.layers.{i}"
    gu_key = f"{pfx}.mlp.gate_up_proj.weight"
    gu_p   = params[gu_key]
    packed.add(gu_key)
    targets[f"{pfx}.mlp.gate_proj.weight"] = gu_p.narrow(0, 0, inter)
    targets[f"{pfx}.mlp.up_proj.weight"]   = gu_p.narrow(0, inter, inter)

    if m.is_full(i):
      qkv_key = f"{pfx}.self_attn.qkv_proj.weight"
      qkv_p   = params[qkv_key]
      packed.add(qkv_key)
      targets[f"{pfx}.self_attn.q_proj.weight"] = qkv_p.narrow(0, 0, q_dim)
      targets[f"{pfx}.self_attn.k_proj.weight"] = qkv_p.narrow(0, q_dim, kv_dim)
      targets[f"{pfx}.self_attn.v_proj.weight"] = qkv_p.narrow(
        0, q_dim + kv_dim, kv_dim,
      )
    else:
      in_key = f"{pfx}.linear_attn.in_proj.weight"
      in_p   = params[in_key]
      packed.add(in_key)
      off    = 0
      shards = (
        ("in_proj_qkv", m.conv_dim),
        ("in_proj_z", m.v_dim),
        ("in_proj_a", hv),
        ("in_proj_b", hv),
      )
      for name, size in shards:
        targets[f"{pfx}.linear_attn.{name}.weight"] = in_p.narrow(0, off, size)
        off += size

  for name, param in params.items():
    if name not in packed:
      targets[name] = param
  return targets

def load_model(model, path):
  files = sorted(glob(os.path.join(path, "*.safetensors")))
  assert files

  targets = _build_targets(model)

  def load_file(file):
    names = []
    with torch.no_grad(), safe_open(file, framework="pt", device="cpu") as f:
      for name in f.keys():
        if name.startswith(("model.visual.", "mtp.")):
          continue
        para_name = name.replace("model.language_model.", "model.", 1)
        dst       = targets[para_name]
        tensor    = f.get_tensor(name)
        assert dst.shape == tensor.shape
        dst.copy_(tensor)
        names.append(para_name)
    return names

  loaded  = set()
  workers = min(LOAD_WORKERS, len(files))
  with ThreadPoolExecutor(max_workers=workers) as pool:
    for names in pool.map(load_file, files):
      for para_name in names:
        assert para_name not in loaded
        loaded.add(para_name)

  assert loaded == targets.keys()
