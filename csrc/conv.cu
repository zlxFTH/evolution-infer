#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

// qkv / out: [N, C]，weight: [4, C]，conv_state: [max_seqs, 3, C]。
// 第 b 条序列占 [q_offsets[b], q_offsets[b+1])，状态槽为 gdn_ids[b]。
// 每个通道独立计算。out 保存激活值，状态只保存最近 3 行原始 QKV。
constexpr int kKernelSize    = 4;
constexpr int kHistory       = kKernelSize - 1;
constexpr int kVec           = 8;   // 一个 uint4 装 8 个 BF16 通道
constexpr int kThreads       = 64;  // 每个 block 处理 512 个通道
constexpr int kScalarThreads = 256;
constexpr int kShortMaxQ     = 32;
constexpr int kTileTokens    = 64;

// 单通道，s0、s1、s2 按时间从旧到新排列，x 为当前输入。
// 从当前项向前累加，改变 FMA 顺序会影响 FP32 舍入。
__device__ __forceinline__ float conv_silu(
    float s0, float s1, float s2, float x,
    float w0, float w1, float w2, float w3) {
  float acc = x * w3;
  acc = fmaf(s2, w2, acc);
  acc = fmaf(s1, w1, acc);
  acc = fmaf(s0, w0, acc);
  return acc / (1.0f + __expf(-acc));
}

__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float* out) {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  #pragma unroll
  for (int i = 0; i < kVec / 2; ++i) {
    float2 pair = __bfloat1622float2(pairs[i]);
    out[2 * i]     = pair.x;
    out[2 * i + 1] = pair.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* in) {
  uint4 raw;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
  #pragma unroll
  for (int i = 0; i < kVec / 2; ++i) {
    pairs[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  return raw;
}

// 一个线程负责连续 8 个通道，权重和 FP32 滑窗跨 token 复用。
struct ConvWindow {
  float w0[kVec], w1[kVec], w2[kVec], w3[kVec];
  float s0[kVec], s1[kVec], s2[kVec];

  __device__ __forceinline__ void load_weights(const uint4* w, int stride) {
    unpack_bf16x8(__ldg(w + 0 * stride), w0);
    unpack_bf16x8(__ldg(w + 1 * stride), w1);
    unpack_bf16x8(__ldg(w + 2 * stride), w2);
    unpack_bf16x8(__ldg(w + 3 * stride), w3);
  }

  __device__ __forceinline__ void load_history(uint4 a, uint4 b, uint4 c) {
    unpack_bf16x8(a, s0);
    unpack_bf16x8(b, s1);
    unpack_bf16x8(c, s2);
  }

  __device__ __forceinline__ uint4 step(uint4 input) {
    float x[kVec], y[kVec];
    unpack_bf16x8(input, x);
    #pragma unroll
    for (int i = 0; i < kVec; ++i) {
      y[i] = conv_silu(
          s0[i], s1[i], s2[i], x[i], w0[i], w1[i], w2[i], w3[i]);
      s0[i] = s1[i];
      s1[i] = s2[i];
      s2[i] = x[i];
    }
    return pack_bf16x8(y);
  }
};

// stride 是每行元素数。向量路径按 uint4 计为 C / 8，标量路径为 C。
__device__ __forceinline__ int64_t state_offset(int slot, int stride, int col) {
  return static_cast<int64_t>(slot) * kHistory * stride + col;
}

// Decode：每条序列恰好一个 token，序列号就是输入行号。
__global__ __launch_bounds__(kThreads) void conv1d_decode_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    const uint4* __restrict__ weight,
    uint4* __restrict__ conv_state,
    const int32_t* __restrict__ gdn_ids,
    uint4* __restrict__ out,
    int stride) {
  const int col = blockIdx.x * kThreads + threadIdx.x;
  if (col >= stride) return;
  const int seq  = blockIdx.y;
  const int slot = gdn_ids[seq];
  if (slot < 0) return;

  ConvWindow window;
  window.load_weights(weight + col, stride);
  uint4* state = conv_state + state_offset(slot, stride, col);
  const uint4 raw0 = state[0];
  const uint4 raw1 = state[stride];
  const uint4 raw2 = state[2 * stride];
  window.load_history(raw0, raw1, raw2);

  const int64_t index = static_cast<int64_t>(seq) * stride + col;
  const uint4 input   = qkv[index];
  state[0]          = raw1;
  state[stride]     = raw2;
  state[2 * stride] = input;
  out[index]        = window.step(input);
}

// 短序列：沿时间轴顺序滑动，每条序列只读写一次全局状态。
__global__ __launch_bounds__(kThreads) void conv1d_varlen_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    const uint4* __restrict__ weight,
    uint4* __restrict__ conv_state,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ gdn_ids,
    uint4* __restrict__ out,
    int stride) {
  const int col = blockIdx.x * kThreads + threadIdx.x;
  if (col >= stride) return;
  const int seq  = blockIdx.y;
  const int slot = gdn_ids[seq];
  if (slot < 0) return;

  const int start = q_offsets[seq];
  const int end   = q_offsets[seq + 1];
  if (start >= end) return;

  ConvWindow window;
  window.load_weights(weight + col, stride);
  uint4* state = conv_state + state_offset(slot, stride, col);
  uint4 raw0 = state[0];
  uint4 raw1 = state[stride];
  uint4 raw2 = state[2 * stride];
  window.load_history(raw0, raw1, raw2);

  // 同步保留原始 BF16，写回时无需从 FP32 重新转换。
  for (int t = start; t < end; ++t) {
    const int64_t index = static_cast<int64_t>(t) * stride + col;
    const uint4 input   = qkv[index];
    out[index] = window.step(input);
    raw0 = raw1;
    raw1 = raw2;
    raw2 = input;
  }
  state[0]          = raw0;
  state[stride]     = raw1;
  state[2 * stride] = raw2;
}

// 长序列：不同时间块并行计算，只读旧状态，统一在下一个 kernel 写回。
__global__ __launch_bounds__(kThreads) void conv1d_prefill_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    const uint4* __restrict__ weight,
    const uint4* __restrict__ conv_state,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ gdn_ids,
    uint4* __restrict__ out,
    int stride) {
  const int col = blockIdx.x * kThreads + threadIdx.x;
  if (col >= stride) return;
  const int seq  = blockIdx.z;
  const int slot = gdn_ids[seq];
  if (slot < 0) return;

  const int start = q_offsets[seq] + blockIdx.y * kTileTokens;
  if (start >= q_offsets[seq + 1]) return;
  const int end = min(start + kTileTokens, q_offsets[seq + 1]);

  ConvWindow window;
  window.load_weights(weight + col, stride);

  // 首块接上缓存，其余块直接读块起点前的 3 行，无需等待前一块。
  const uint4* history = blockIdx.y == 0
      ? conv_state + state_offset(slot, stride, col)
      : qkv + static_cast<int64_t>(start - kHistory) * stride + col;
  window.load_history(
      __ldg(history), __ldg(history + stride), __ldg(history + 2 * stride));

  for (int t = start; t < end; ++t) {
    const int64_t index = static_cast<int64_t>(t) * stride + col;
    out[index] = window.step(__ldg(qkv + index));
  }
}

// 同批可能有不足 3 个 token 的短序列，缺的行从旧状态末尾补齐。
__global__ __launch_bounds__(kThreads) void update_conv_state_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    uint4* __restrict__ conv_state,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ gdn_ids,
    int stride) {
  const int col = blockIdx.x * kThreads + threadIdx.x;
  if (col >= stride) return;
  const int seq  = blockIdx.y;
  const int slot = gdn_ids[seq];
  if (slot < 0) return;

  const int start = q_offsets[seq];
  const int end   = q_offsets[seq + 1];
  if (start >= end) return;

  uint4* state = conv_state + state_offset(slot, stride, col);
  // 取 [旧状态, 当前段] 的最后 3 行。从旧到新写，避免覆盖待用的行。
  #pragma unroll
  for (int i = 0; i < kHistory; ++i) {
    const int t = end - kHistory + i;
    state[i * stride] = t < start
        ? state[(end - start + i) * stride]
        : qkv[static_cast<int64_t>(t) * stride + col];
  }
}

// 标量路径：FP32、FP16，或不满足向量访存条件的 BF16。
template <typename T>
__device__ __forceinline__ float to_f32(T x) { return static_cast<float>(x); }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
  return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T from_f32(float x) { return static_cast<T>(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}
template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
  return __float2half(x);
}

template <typename T>
__global__ void conv1d_scalar_kernel(
    const T* __restrict__ qkv,
    const T* __restrict__ weight,
    T* __restrict__ conv_state,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ gdn_ids,
    T* __restrict__ out,
    int stride) {
  const int col = blockIdx.x * kScalarThreads + threadIdx.x;
  if (col >= stride) return;
  const int seq  = blockIdx.y;
  const int slot = gdn_ids[seq];
  if (slot < 0) return;

  const int start = q_offsets[seq];
  const int end   = q_offsets[seq + 1];
  if (start >= end) return;

  const float w0 = to_f32(weight[col]);
  const float w1 = to_f32(weight[stride + col]);
  const float w2 = to_f32(weight[2 * stride + col]);
  const float w3 = to_f32(weight[3 * stride + col]);

  T* state = conv_state + state_offset(slot, stride, col);
  T raw0 = state[0];
  T raw1 = state[stride];
  T raw2 = state[2 * stride];
  float s0 = to_f32(raw0);
  float s1 = to_f32(raw1);
  float s2 = to_f32(raw2);

  for (int t = start; t < end; ++t) {
    const int64_t index = static_cast<int64_t>(t) * stride + col;
    const T input       = qkv[index];
    const float x       = to_f32(input);
    out[index] = from_f32<T>(conv_silu(s0, s1, s2, x, w0, w1, w2, w3));
    s0 = s1;
    s1 = s2;
    s2 = x;
    raw0 = raw1;
    raw1 = raw2;
    raw2 = input;
  }
  state[0]          = raw0;
  state[stride]     = raw1;
  state[2 * stride] = raw2;
}

bool aligned_for_uint4(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

torch::Tensor conv(
    torch::Tensor qkv,
    torch::Tensor weight,
    torch::Tensor conv_state,
    torch::Tensor q_offsets,
    torch::Tensor gdn_ids,
    int64_t max_q_len) {
  const int N = int(qkv.size(0));
  const int C = int(qkv.size(1));
  const int B = int(gdn_ids.size(0));

  auto out = torch::empty_like(qkv);
  if (B == 0 || C == 0 || N == 0) return out;

  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* offsets = q_offsets.data_ptr<int32_t>();
  const auto* slots   = gdn_ids.data_ptr<int32_t>();

  const bool vectorized =
      qkv.scalar_type() == torch::kBFloat16 && C % kVec == 0 &&
      aligned_for_uint4(qkv) && aligned_for_uint4(weight) &&
      aligned_for_uint4(conv_state) && aligned_for_uint4(out);

  if (vectorized) {
    const int stride = C / kVec;
    const int blocks = (stride + kThreads - 1) / kThreads;
    const dim3 grid(blocks, B);

    const auto* input = reinterpret_cast<const uint4*>(qkv.data_ptr());
    const auto* w     = reinterpret_cast<const uint4*>(weight.data_ptr());
    auto* state       = reinterpret_cast<uint4*>(conv_state.data_ptr());
    auto* output      = reinterpret_cast<uint4*>(out.data_ptr());

    if (max_q_len == 1 && N == B) {
      conv1d_decode_bf16x8_kernel<<<grid, kThreads, 0, stream>>>(
          input, w, state, slots, output, stride);
    } else if (max_q_len <= kShortMaxQ) {
      conv1d_varlen_bf16x8_kernel<<<grid, kThreads, 0, stream>>>(
          input, w, state, offsets, slots, output, stride);
    } else {
      const int tiles = (max_q_len + kTileTokens - 1) / kTileTokens;
      const dim3 tile_grid(blocks, tiles, B);
      conv1d_prefill_bf16x8_kernel<<<tile_grid, kThreads, 0, stream>>>(
          input, w, state, offsets, slots, output, stride);
      update_conv_state_bf16x8_kernel<<<grid, kThreads, 0, stream>>>(
          input, state, offsets, slots, stride);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  const dim3 grid((C + kScalarThreads - 1) / kScalarThreads, B);
  if (qkv.scalar_type() == torch::kFloat32) {
    conv1d_scalar_kernel<float><<<grid, kScalarThreads, 0, stream>>>(
        qkv.data_ptr<float>(), weight.data_ptr<float>(),
        conv_state.data_ptr<float>(), offsets, slots, out.data_ptr<float>(), C);
  } else if (qkv.scalar_type() == torch::kBFloat16) {
    conv1d_scalar_kernel<__nv_bfloat16><<<grid, kScalarThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
        offsets, slots,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), C);
  } else if (qkv.scalar_type() == torch::kFloat16) {
    conv1d_scalar_kernel<__half><<<grid, kScalarThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(conv_state.data_ptr<at::Half>()),
        offsets, slots, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), C);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for conv");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("conv", &conv, "Fused Causal Conv1d + SiLU");
}
