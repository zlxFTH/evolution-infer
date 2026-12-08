import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig

import torch
from torch.utils.cpp_extension import include_paths, library_paths

_CACHE = {}

def _find_nvcc():
  nvcc = shutil.which("nvcc")
  if nvcc is not None:
    return nvcc
  cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
  cand = Path(cuda_home) / "bin" / "nvcc"
  assert cand.is_file(), f"nvcc not found: {cand}"
  return str(cand)

def load_cuda(name, src_path):
  if name in _CACHE:
    return _CACHE[name]
  src = Path(src_path).resolve()
  cap = torch.cuda.get_device_capability()
  arch = f"sm_{cap[0]}{cap[1]}"
  key = hashlib.sha256(
    f"{torch.__version__}:{arch}:".encode() + src.read_bytes(),
  ).hexdigest()[:16]
  cache_dir = Path.home() / ".cache" / "evo_infer"
  cache_dir.mkdir(parents=True, exist_ok=True)
  so = cache_dir / f"{name}_{arch}_{key}.so"
  if not so.is_file():
    tmp = cache_dir / f"{name}_{os.getpid()}.so"
    inc = include_paths(True) + [sysconfig.get_path("include")]
    lib = library_paths(True)
    cmd = [
      _find_nvcc(), "-O3", "--use_fast_math", "-std=c++20", "-shared",
      f"-arch={arch}", "-Xcompiler", "-fPIC",
      "-diag-suppress=3189,20013,20015",
      f"-DTORCH_EXTENSION_NAME={name}", "-DTORCH_API_INCLUDE_EXTENSION_H",
      *(f"-I{p}" for p in inc), str(src), "-o", str(tmp),
      *(f"-L{p}" for p in lib),
      *(f"-Xlinker" if k == 0 else f"-rpath={p}" for p in lib for k in (0, 1)),
      "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu",
      "-ltorch_cuda", "-ltorch_python",
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(so)
  spec = importlib.util.spec_from_file_location(name, str(so))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  _CACHE[name] = mod
  return mod
