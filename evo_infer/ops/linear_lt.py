"""Exact-shape BF16 cuBLASLt plans for Qwen-27B verification."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evo_infer.ops.cuda_ext import load_cuda

PLAN_PATH = Path(
  '/root/autodl-tmp/evolution-infer/results/cublaslt_plans_qwen27b.json'
)
WORK_BYTES = 64 << 20
SHAPES = {
  'mlp.gate_up_proj': (34816, 5120),
  'mlp.down_proj': (5120, 17408),
  'gdn.in_proj': (16480, 5120),
  'gdn.out_proj': (5120, 6144),
  'attn.qkv_proj': (14336, 5120),
  'attn.o_proj': (5120, 6144),
  'lm_head': (248320, 5120),
}

_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <torch/csrc/utils/pybind.h>
#include <cstring>
#include <memory>
#include <vector>

namespace py = pybind11;
namespace {
void check(cublasStatus_t status) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLASLt: ", int(status));
}

struct Plan {
  int m, n, k;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo{};

  ~Plan() {
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }

  void init(int rows, int cols, int inner) {
    m = rows;
    n = cols;
    k = inner;
    // Column-major views: Y^T[N,M] = transpose(W^T[K,N]) * X^T[K,M].
    check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    check(cublasLtMatmulDescSetAttribute(
      op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    check(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
    check(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
    check(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
  }

  bool valid(cublasLtHandle_t handle, size_t bytes) const {
    cublasLtMatmulHeuristicResult_t r{};
    auto status = cublasLtMatmulAlgoCheck(
      handle, op, a, b, c, c, &algo, &r);
    return status == CUBLAS_STATUS_SUCCESS && r.state == CUBLAS_STATUS_SUCCESS
      && r.workspaceSize <= bytes;
  }
};

struct Plans {
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  int device = c10::cuda::current_device();
  size_t bytes;
  std::vector<std::unique_ptr<Plan>> items;

  explicit Plans(size_t bytes) : bytes(bytes) {}
  Plans(const Plans&) = delete;

  py::list search(int m, int n, int k) {
    Plan p;
    p.init(m, n, k);
    cublasLtMatmulPreference_t pref;
    check(cublasLtMatmulPreferenceCreate(&pref));
    auto status = cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
    constexpr int limit = 32;
    cublasLtMatmulHeuristicResult_t results[limit]{};
    int count = 0;
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulAlgoGetHeuristic(
        handle, p.op, p.a, p.b, p.c, p.c, pref, limit, results, &count);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    py::list found;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) return found;
    check(status);
    for (int i = 0; i < count; ++i) {
      const auto& r = results[i];
      if (r.state != CUBLAS_STATUS_SUCCESS) continue;
      if (r.workspaceSize > bytes) continue;
      p.algo = r.algo;
      if (!p.valid(handle, bytes)) continue;
      auto raw = reinterpret_cast<const char*>(&p.algo);
      found.append(py::bytes(raw, sizeof(p.algo)));
    }
    return found;
  }

  int add(int m, int n, int k, py::bytes raw) {
    auto p = std::make_unique<Plan>();
    if (PyBytes_Size(raw.ptr()) != sizeof(p->algo)) return -1;
    std::memcpy(&p->algo, PyBytes_AsString(raw.ptr()), sizeof(p->algo));
    p->init(m, n, k);
    if (!p->valid(handle, bytes)) return -1;
    items.push_back(std::move(p));
    return int(items.size()) - 1;
  }

  at::Tensor run(
    int idx, const at::Tensor& work, at::Tensor out,
    const at::Tensor& x, const at::Tensor& w
  ) const {
    const auto& p = *items.at(idx);
    auto aligned = [&](const at::Tensor& t) {
      return t.is_cuda() && t.get_device() == device && t.is_contiguous()
        && reinterpret_cast<uintptr_t>(t.data_ptr()) % 256 == 0;
    };
    auto matrix = [&](const at::Tensor& t, int rows, int cols) {
      return aligned(t) && t.scalar_type() == at::kBFloat16 && t.dim() == 2
        && t.size(0) == rows && t.size(1) == cols;
    };
    auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(stream.device_index() == device && aligned(work)
      && work.scalar_type() == at::kByte && work.nbytes() >= bytes
      && matrix(out, p.m, p.n) && matrix(x, p.m, p.k) && matrix(w, p.n, p.k),
      "invalid cuBLASLt buffers");
    float alpha = 1, beta = 0;
    auto status = cublasLtMatmul(
      handle, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta,
      out.data_ptr(), p.c, out.data_ptr(), p.c, &p.algo,
      work.data_ptr(), bytes, stream);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
      throw py::value_error("unsupported cuBLASLt plan");
    }
    check(status);
    return out;
  }
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("version") = cublasLtGetVersion();
  py::class_<Plans>(m, "Plans", py::module_local())
    .def(py::init<size_t>())
    .def("search", &Plans::search)
    .def("add", &Plans::add)
    .def("run", &Plans::run);
}
"""

def load_lt():
  key = hashlib.sha256(_SRC.encode()).hexdigest()[:12]
  with TemporaryDirectory() as tmp:
    src = Path(tmp) / 'linear_lt.cu'
    src.write_text(_SRC, encoding='utf-8')
    return load_cuda(f'linear_lt_{key}', src)

def metadata(device):
  return dict(
    gpu=torch.cuda.get_device_name(device),
    sm=list(torch.cuda.get_device_capability(device)),
    torch=str(torch.__version__), cuda=torch.version.cuda,
    workspace_bytes=WORK_BYTES,
  )

def projections(model):
  for layer in model.model.layers:
    yield 'mlp.gate_up_proj', layer.mlp.gate_up_proj
    yield 'mlp.down_proj', layer.mlp.down_proj
    if layer.is_full:
      yield 'attn.qkv_proj', layer.self_attn.qkv_proj
      yield 'attn.o_proj', layer.self_attn.o_proj
    else:
      yield 'gdn.in_proj', layer.linear_attn.in_proj
      yield 'gdn.out_proj', layer.linear_attn.out_proj
  yield 'lm_head', model.lm_head

def compatible(t, device):
  return (
    t.ndim == 2 and t.is_cuda and t.device == device
    and t.dtype == torch.bfloat16 and t.is_contiguous()
    and t.data_ptr() % 256 == 0
  )

class LtPlans:
  """Build once on the worker thread, outside graph capture."""

  def __init__(self, path, device):
    self._index = {}
    try:
      data = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
      return
    if data.get('config') != metadata(device) or not data.get('plans'):
      return
    with torch.cuda.device(device):
      lt = load_lt()
      if data.get('cublaslt') != lt.version:
        return
      self._plans = lt.Plans(WORK_BYTES)
      for row in data['plans']:
        name, m = row['proj'], row['m']
        n, k = row['n'], row['k']
        if SHAPES.get(name) != (n, k) or not 1 <= m <= 144:
          continue
        try:
          raw = bytes.fromhex(row['algo'])
        except ValueError:
          continue
        idx = self._plans.add(m, n, k, raw)
        if idx >= 0:
          self._index[name, m] = idx

  def __bool__(self):
    return bool(self._index)

  def get(self, proj, m):
    return self._index.get((proj, m))

  def run(self, idx, work, out, x, w):
    return self._plans.run(idx, work, out, x, w)
