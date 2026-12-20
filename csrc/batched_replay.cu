#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/SmallVector.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <pybind11/stl.h>

namespace {
using torch::Tensor;
using BF16 = __nv_bfloat16;

// Same channel vectors and causal filter as conv.cu.
constexpr int kWarp = 32;
constexpr int kTaps = 4;
constexpr int kHistory = kTaps - 1;
constexpr int kPack = sizeof(uint4) / sizeof(BF16);
constexpr int kConvThreads = 2 * kWarp;

// The partition is part of the FP32 reduction order in gdn_decode.cu.
constexpr int kVec = sizeof(float4) / sizeof(float);
constexpr int kD = kWarp * kVec;
constexpr int kWarps = 4;
constexpr int kRows = kD / kWarps;
constexpr float kNormFloor = 1e-12f;
constexpr float kSoftplusCutoff = 20.0f;

struct Shape {
  int slots, heads, repeat, qk, channels, pitch;
};

struct alignas(uint4) Pack {
  __nv_bfloat162 pairs[kPack / 2];
};

struct Layer {
  BF16* projection;  // [Q K V Z A B]; replay consumes K and V in place
  const Pack* weight;
  const BF16* log_a;
  const BF16* bias;
};

struct Row {
  int start, end, src, dst;
};

__device__ __forceinline__ void unpack(const Pack& raw, float* out) {
  #pragma unroll
  for (int i = 0; i < kPack / 2; ++i) {
    float2 pair = __bfloat1622float2(raw.pairs[i]);
    out[2 * i] = pair.x;
    out[2 * i + 1] = pair.y;
  }
}

__global__ __launch_bounds__(kConvThreads) void replay_conv_kernel(
    const Layer* layers, const Row* rows, Pack* state, Shape shape) {
  const int col = blockIdx.x * kConvThreads + threadIdx.x;
  const int width = shape.channels / kPack;
  if (col >= width) return;
  const Layer layer = layers[blockIdx.z];
  const Row row = rows[blockIdx.y];
  const int stride = shape.pitch / kPack;
  auto* token = reinterpret_cast<Pack*>(layer.projection) + col;
  const int64_t base = int64_t(blockIdx.z) * shape.slots;
  auto* src = state + (base + row.src) * kHistory * width + col;
  auto* dst = state + (base + row.dst) * kHistory * width + col;

  // Q never enters the state update. Advance its raw history only.
  if (col < shape.qk / kPack) {
    #pragma unroll
    for (int i = 0; i < kHistory; ++i) {
      int t = row.end - kHistory + i;
      dst[i * width] = t < row.start ? src[(row.end - row.start + i) * width]
                                    : token[int64_t(t) * stride];
    }
    return;
  }

  float w[kTaps][kPack], s[kHistory][kPack];
  Pack raw[kHistory];
  #pragma unroll
  for (int i = 0; i < kTaps; ++i) {
    unpack(layer.weight[i * width + col], w[i]);
  }
  #pragma unroll
  for (int i = 0; i < kHistory; ++i) {
    raw[i] = src[i * width];
    unpack(raw[i], s[i]);
  }
  for (int t = row.start; t < row.end; ++t) {
    auto& cell = token[int64_t(t) * stride];
    Pack input = cell;
    float x[kPack], y[kPack];
    unpack(input, x);
    #pragma unroll
    for (int i = 0; i < kPack; ++i) {
      float acc = x[i] * w[kHistory][i];
      #pragma unroll
      for (int j = kHistory - 1; j >= 0; --j) {
        acc = fmaf(s[j][i], w[j][i], acc);
      }
      y[i] = acc / (1.0f + __expf(-acc));
      #pragma unroll
      for (int j = 1; j < kHistory; ++j) s[j - 1][i] = s[j][i];
      s[kHistory - 1][i] = x[i];
    }
    #pragma unroll
    for (int i = 0; i < kPack / 2; ++i) {
      cell.pairs[i] = __floats2bfloat162_rn(y[2 * i], y[2 * i + 1]);
    }
    #pragma unroll
    for (int j = 1; j < kHistory; ++j) raw[j - 1] = raw[j];
    raw[kHistory - 1] = input;
  }
  #pragma unroll
  for (int i = 0; i < kHistory; ++i) dst[i * width] = raw[i];
}

__device__ __forceinline__ float4 load4(const BF16* p) {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(p);
  float2 lo = __bfloat1622float2(pairs[0]);
  float2 hi = __bfloat1622float2(pairs[1]);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ __launch_bounds__(kWarp * kWarps) void replay_gdn_kernel(
    const Layer* layers, const Row* rows, float4* state, Shape shape) {
  const Layer layer = layers[blockIdx.z];
  const Row row = rows[blockIdx.y];
  const int h = blockIdx.x, tx = threadIdx.x, ty = threadIdx.y;
  const int k0 = ty * kRows;
  const int key = shape.qk + (h / shape.repeat) * kD + tx * kVec;
  const int value = 2 * shape.qk + h * kD + tx * kVec;
  const int gate = shape.channels + shape.heads * kD + h;
  const float neg_a = -__expf(__bfloat162float(__ldg(layer.log_a + h)));
  const float bias = __bfloat162float(__ldg(layer.bias + h));
  const int64_t base = int64_t(blockIdx.z) * shape.slots;
  const int64_t src = (base + row.src) * shape.heads + h;
  const int64_t dst = (base + row.dst) * shape.heads + h;
  const auto* in = state + (src * kD + k0) * kWarp + tx;
  auto* out = state + (dst * kD + k0) * kWarp + tx;
  __shared__ float k[kD], part[kVec][kWarps][kWarp];
  float4 s[kRows];
  #pragma unroll
  for (int i = 0; i < kRows; ++i) s[i] = __ldcs(in + i * kWarp);

  for (int t = row.start; t < row.end; ++t) {
    const auto* p = layer.projection + int64_t(t) * shape.pitch;
    if (ty == 1) {  // K warp of fused_gdn_decode_kernel<false, false>
      float4 v = load4(p + key);
      float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      #pragma unroll
      for (int step = kWarp / 2; step; step >>= 1) {
        sq += __shfl_xor_sync(~0u, sq, step);
      }
      float inv = rsqrtf(fmaxf(sq, kNormFloor));
      k[tx * kVec] = v.x * inv;
      k[tx * kVec + 1] = v.y * inv;
      k[tx * kVec + 2] = v.z * inv;
      k[tx * kVec + 3] = v.w * inv;
    }
    float a = __bfloat162float(__ldg(p + gate)) + bias;
    float b = __bfloat162float(__ldg(p + gate + shape.heads));
    float beta = __bfloat162float(
        __float2bfloat16(__fdividef(1.0f, 1.0f + __expf(-b))));
    float softplus = a > kSoftplusCutoff ? a : log1pf(__expf(a));
    float decay = __expf(neg_a * softplus);
    __syncthreads();

    float4 mem = {};
    #pragma unroll
    for (int i = 0; i < kRows; ++i) {
      float kk = k[k0 + i];
      s[i].x *= decay;
      s[i].y *= decay;
      s[i].z *= decay;
      s[i].w *= decay;
      mem.x = fmaf(s[i].x, kk, mem.x);
      mem.y = fmaf(s[i].y, kk, mem.y);
      mem.z = fmaf(s[i].z, kk, mem.z);
      mem.w = fmaf(s[i].w, kk, mem.w);
    }
    part[0][ty][tx] = mem.x;
    part[1][ty][tx] = mem.y;
    part[2][ty][tx] = mem.z;
    part[3][ty][tx] = mem.w;
    __syncthreads();

    float4 v = load4(p + value);
    float4 sum = {};
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum.x += part[0][w][tx];
      sum.y += part[1][w][tx];
      sum.z += part[2][w][tx];
      sum.w += part[3][w][tx];
    }
    float dx = (v.x - sum.x) * beta, dy = (v.y - sum.y) * beta;
    float dz = (v.z - sum.z) * beta, dw = (v.w - sum.w) * beta;
    #pragma unroll
    for (int i = 0; i < kRows; ++i) {
      float kk = k[k0 + i];
      s[i].x = fmaf(kk, dx, s[i].x);
      s[i].y = fmaf(kk, dy, s[i].y);
      s[i].z = fmaf(kk, dz, s[i].z);
      s[i].w = fmaf(kk, dw, s[i].w);
    }
    if (t + 1 < row.end) __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < kRows; ++i) __stcs(out + i * kWarp, s[i]);
}

using Weights = std::tuple<int, Tensor, Tensor, Tensor>;

BF16* bf16(const Tensor& t) {
  return reinterpret_cast<BF16*>(t.data_ptr<at::BFloat16>());
}

void check_aligned(const void* ptr) {
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0,
              "batched replay requires 16-byte aligned data");
}

class Replay {
  Tensor conv, recur;
  std::vector<Weights> owners;
  std::vector<Layer> layers;
  Shape shape;
  int limit;

 public:
  Replay(Tensor c, Tensor r, std::vector<Weights> weights, int max_keep)
      : conv(c), recur(r), owners(std::move(weights)), limit(max_keep) {
    TORCH_CHECK(c.is_cuda() && c.is_contiguous() && c.dim() == 4);
    TORCH_CHECK(r.device() == c.device() && r.is_contiguous() && r.dim() == 5);
    TORCH_CHECK(c.size(0) == r.size(0) && c.size(0) == owners.size());
    TORCH_CHECK(c.size(1) == r.size(1) && c.size(2) == kHistory);
    TORCH_CHECK(r.size(3) == kD && r.size(4) == kD);
    TORCH_CHECK(c.size(1) > 0 && c.size(1) % 2 == 0);
    check_aligned(bf16(c));
    check_aligned(r.data_ptr<float>());
    int heads = r.size(2), channels = c.size(3), v = heads * kD;
    int qk = (channels - v) / 2;
    int pitch = channels + v + 2 * heads;
    TORCH_CHECK(qk > 0 && qk % kD == 0 && 2 * qk + v == channels);
    TORCH_CHECK(heads % (qk / kD) == 0 && pitch % kPack == 0);
    shape = {int(c.size(1)), heads, heads / (qk / kD), qk, channels, pitch};
    for (const auto& [id, w, a, dt] : owners) {
      TORCH_CHECK(w.is_contiguous() && w.numel() == kTaps * channels);
      TORCH_CHECK(a.numel() == heads && dt.numel() == heads);
      TORCH_CHECK(w.device() == c.device() && a.device() == c.device());
      TORCH_CHECK(dt.device() == c.device() && a.is_contiguous());
      TORCH_CHECK(dt.is_contiguous());
      auto* filter = bf16(w);
      check_aligned(filter);
      layers.push_back({nullptr, reinterpret_cast<const Pack*>(filter),
                        bf16(a), bf16(dt)});
    }
  }

  // Same arguments as LLM._replay_gdn. Keep the trace alive until the
  // replay stream joins its producer, as in LLM._pending_replay.
  void run(py::list in_ids, py::list out_ids, py::list spans, py::list trace) {
    c10::cuda::CUDAGuard guard(conv.device());
    const int n = spans.size(), count = layers.size();
    const int half = shape.slots / 2;
    TORCH_CHECK(n > 0 && n <= half);
    TORCH_CHECK(n == in_ids.size() && n == out_ids.size());
    c10::SmallVector<uint8_t> used(half, 0);
    const int64_t bytes = count * sizeof(Layer) + n * sizeof(Row);
    auto host = torch::empty({bytes}, torch::TensorOptions().device(torch::kCPU)
        .dtype(torch::kUInt8).pinned_memory(true));
    auto* table = reinterpret_cast<Layer*>(host.data_ptr());
    auto* rows = reinterpret_cast<Row*>(table + count);
    int last = 0;
    for (int i = 0; i < n; ++i) {
      auto [s, e] = spans[i].cast<std::pair<int, int>>();
      int src = in_ids[i].cast<int>(), dst = out_ids[i].cast<int>();
      TORCH_CHECK(last <= s && s < e && e - s <= limit);
      TORCH_CHECK(src >= 0 && src < shape.slots);
      TORCH_CHECK(dst == (src + half) % shape.slots);
      const int slot = src % half;
      TORCH_CHECK(!used[slot], "duplicate logical replay slot ", slot);
      used[slot] = 1;
      rows[i] = {s, e, src, dst};
      last = e;
    }
    // The last B gate ends at the packed row boundary, beyond the QKV view.
    const size_t required = size_t(last) * shape.pitch;
    for (int i = 0; i < count; ++i) {
      int id = std::get<0>(owners[i]);
      auto qkv = trace[id].cast<py::tuple>()[0].cast<Tensor>();
      TORCH_CHECK(qkv.device() == conv.device() && qkv.dim() == 2);
      TORCH_CHECK(qkv.size(0) >= last && qkv.size(1) == shape.channels);
      TORCH_CHECK(qkv.stride(0) == shape.pitch && qkv.stride(1) == 1);
      TORCH_CHECK(qkv.storage_offset() + required <=
                  qkv.storage().nbytes() / sizeof(BF16),
                  "QKV storage must include both packed gates");
      table[i] = layers[i];
      table[i].projection = bf16(qkv);
      check_aligned(table[i].projection);
    }
    // One asynchronous DMA. PyTorch retires both buffers on this stream.
    auto device = host.to(conv.device(), torch::kUInt8, true);
    auto* desc = reinterpret_cast<const Layer*>(device.data_ptr());
    auto* spans_gpu = reinterpret_cast<const Row*>(desc + count);
    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = (shape.channels / kPack + kConvThreads - 1) / kConvThreads;
    dim3 conv_grid(blocks, n, count), gdn_grid(shape.heads, n, count);
    replay_conv_kernel<<<conv_grid, kConvThreads, 0, stream>>>(
        desc, spans_gpu, reinterpret_cast<Pack*>(bf16(conv)), shape);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    replay_gdn_kernel<<<gdn_grid, dim3(kWarp, kWarps), 0, stream>>>(
        desc, spans_gpu, reinterpret_cast<float4*>(recur.data_ptr<float>()),
        shape);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Replay>(m, "Replay")
      .def(py::init<Tensor, Tensor, std::vector<Weights>, int>())
      .def("run", &Replay::run);
}
