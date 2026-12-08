#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace {

constexpr int kVec = 8;        // 8 x bf16 = 16 bytes (uint4 / LDG.128)
constexpr int kThreads = 64;   // 2 warps = 512 channels / block (320 blks@B=16)
constexpr int kTileT = 64;     // Time tile for long prefill SM saturation
constexpr int kShortMaxQ = 32; // Threshold between serial verify & tiled prefill

__device__ __forceinline__ float fast_silu(float x) {
  return x / (1.0f + __expf(-x));
}

// Unpack 8 bf16 values from a 128-bit uint4 into 8 fp32 registers.
__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

// Pack 8 fp32 registers into a 128-bit uint4 of 8 bf16 values.
__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  return v;
}

// ---------------------------------------------------------------------------
// Path 1: Decode fast path (max_q_len == 1, N == B, bf16, C % 8 == 0)
// 100% coalesced LDG.128 / STG.128, zero q_offsets indirection, bit-exact
// uint4 state shift without fp32->bf16 round-trips.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void conv1d_decode_bf16x8_kernel(
    const uint4* __restrict__ qkv,         // [B, C8]
    const uint4* __restrict__ weight,      // [4, C8]
    uint4* __restrict__ conv_state,        // [max_seqs, 3, C8]
    const int32_t* __restrict__ gdn_ids,   // [B]
    uint4* __restrict__ out,               // [B, C8]
    int C8) {
  int c8 = blockIdx.x * kThreads + threadIdx.x;
  if (c8 >= C8) return;

  int b = blockIdx.y;
  int slot = gdn_ids[b];
  if (slot < 0) return;

  float w0[8], w1[8], w2[8], w3[8];
  unpack_bf16x8(__ldg(weight + 0 * C8 + c8), w0);
  unpack_bf16x8(__ldg(weight + 1 * C8 + c8), w1);
  unpack_bf16x8(__ldg(weight + 2 * C8 + c8), w2);
  unpack_bf16x8(__ldg(weight + 3 * C8 + c8), w3);

  int64_t s_off = static_cast<int64_t>(slot) * 3 * C8 + c8;
  uint4 raw_s0 = conv_state[s_off + 0 * C8];
  uint4 raw_s1 = conv_state[s_off + 1 * C8];
  uint4 raw_s2 = conv_state[s_off + 2 * C8];

  int64_t x_off = static_cast<int64_t>(b) * C8 + c8;
  uint4 raw_x = qkv[x_off];

  conv_state[s_off + 0 * C8] = raw_s1;
  conv_state[s_off + 1 * C8] = raw_s2;
  conv_state[s_off + 2 * C8] = raw_x;

  float s0[8], s1[8], s2[8], x[8];
  unpack_bf16x8(raw_s0, s0);
  unpack_bf16x8(raw_s1, s1);
  unpack_bf16x8(raw_s2, s2);
  unpack_bf16x8(raw_x, x);

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float acc = fmaf(s0[i], w0[i],
                fmaf(s1[i], w1[i],
                fmaf(s2[i], w2[i], x[i] * w3[i])));
    s0[i] = fast_silu(acc);
  }

  out[x_off] = pack_bf16x8(s0);
}

// ---------------------------------------------------------------------------
// Path 2: Short varlen / Speculative verify (2 <= max_q_len <= 32, bf16)
// Keeps weights & sliding window in registers across all q_len steps:
// single HBM state read + single HBM state write per sequence.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void conv1d_varlen_bf16x8_kernel(
    const uint4* __restrict__ qkv,         // [N, C8]
    const uint4* __restrict__ weight,      // [4, C8]
    uint4* __restrict__ conv_state,        // [max_seqs, 3, C8]
    const int32_t* __restrict__ q_offsets, // [B + 1]
    const int32_t* __restrict__ gdn_ids,   // [B]
    uint4* __restrict__ out,               // [N, C8]
    int C8) {
  int c8 = blockIdx.x * kThreads + threadIdx.x;
  if (c8 >= C8) return;

  int b = blockIdx.y;
  int slot = gdn_ids[b];
  if (slot < 0) return;

  int start = q_offsets[b];
  int end = q_offsets[b + 1];
  if (start >= end) return;

  float w0[8], w1[8], w2[8], w3[8];
  unpack_bf16x8(__ldg(weight + 0 * C8 + c8), w0);
  unpack_bf16x8(__ldg(weight + 1 * C8 + c8), w1);
  unpack_bf16x8(__ldg(weight + 2 * C8 + c8), w2);
  unpack_bf16x8(__ldg(weight + 3 * C8 + c8), w3);

  int64_t s_off = static_cast<int64_t>(slot) * 3 * C8 + c8;
  uint4 raw_s0 = conv_state[s_off + 0 * C8];
  uint4 raw_s1 = conv_state[s_off + 1 * C8];
  uint4 raw_s2 = conv_state[s_off + 2 * C8];

  float s0[8], s1[8], s2[8];
  unpack_bf16x8(raw_s0, s0);
  unpack_bf16x8(raw_s1, s1);
  unpack_bf16x8(raw_s2, s2);

  for (int t = start; t < end; ++t) {
    int64_t x_off = static_cast<int64_t>(t) * C8 + c8;
    uint4 raw_x = qkv[x_off];
    float x[8], y[8];
    unpack_bf16x8(raw_x, x);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = fmaf(s0[i], w0[i],
                  fmaf(s1[i], w1[i],
                  fmaf(s2[i], w2[i], x[i] * w3[i])));
      y[i] = fast_silu(acc);
      s0[i] = s1[i];
      s1[i] = s2[i];
      s2[i] = x[i];
    }

    out[x_off] = pack_bf16x8(y);
    raw_s0 = raw_s1;
    raw_s1 = raw_s2;
    raw_s2 = raw_x;
  }

  conv_state[s_off + 0 * C8] = raw_s0;
  conv_state[s_off + 1 * C8] = raw_s1;
  conv_state[s_off + 2 * C8] = raw_s2;
}

// ---------------------------------------------------------------------------
// Path 3: Long prefill time-tiled parallel kernel (max_q_len > 32, bf16)
// Read-only on conv_state so all time tiles execute in parallel with zero
// data races; followed by tiny update_conv_state_bf16x8_kernel on same stream.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void conv1d_prefill_bf16x8_kernel(
    const uint4* __restrict__ qkv,         // [N, C8]
    const uint4* __restrict__ weight,      // [4, C8]
    const uint4* __restrict__ conv_state,  // [max_seqs, 3, C8] (read-only)
    const int32_t* __restrict__ q_offsets, // [B + 1]
    const int32_t* __restrict__ gdn_ids,   // [B]
    uint4* __restrict__ out,               // [N, C8]
    int C8) {
  int c8 = blockIdx.x * kThreads + threadIdx.x;
  if (c8 >= C8) return;

  int b = blockIdx.z;
  int slot = gdn_ids[b];
  if (slot < 0) return;

  int start = q_offsets[b];
  int end = q_offsets[b + 1];
  int t0 = start + blockIdx.y * kTileT;
  if (t0 >= end) return;
  int t1 = min(t0 + kTileT, end);

  float w0[8], w1[8], w2[8], w3[8];
  unpack_bf16x8(__ldg(weight + 0 * C8 + c8), w0);
  unpack_bf16x8(__ldg(weight + 1 * C8 + c8), w1);
  unpack_bf16x8(__ldg(weight + 2 * C8 + c8), w2);
  unpack_bf16x8(__ldg(weight + 3 * C8 + c8), w3);

  uint4 raw_s0, raw_s1, raw_s2;
  if (blockIdx.y == 0) {
    int64_t s_off = static_cast<int64_t>(slot) * 3 * C8 + c8;
    raw_s0 = __ldg(conv_state + s_off + 0 * C8);
    raw_s1 = __ldg(conv_state + s_off + 1 * C8);
    raw_s2 = __ldg(conv_state + s_off + 2 * C8);
  } else {
    // kTileT == 64 >= 3 guarantees t0 - 3 >= start for all blockIdx.y > 0.
    raw_s0 = __ldg(qkv + static_cast<int64_t>(t0 - 3) * C8 + c8);
    raw_s1 = __ldg(qkv + static_cast<int64_t>(t0 - 2) * C8 + c8);
    raw_s2 = __ldg(qkv + static_cast<int64_t>(t0 - 1) * C8 + c8);
  }

  float s0[8], s1[8], s2[8];
  unpack_bf16x8(raw_s0, s0);
  unpack_bf16x8(raw_s1, s1);
  unpack_bf16x8(raw_s2, s2);

  for (int t = t0; t < t1; ++t) {
    int64_t x_off = static_cast<int64_t>(t) * C8 + c8;
    float x[8], y[8];
    unpack_bf16x8(__ldg(qkv + x_off), x);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = fmaf(s0[i], w0[i],
                  fmaf(s1[i], w1[i],
                  fmaf(s2[i], w2[i], x[i] * w3[i])));
      y[i] = fast_silu(acc);
      s0[i] = s1[i];
      s1[i] = s2[i];
      s2[i] = x[i];
    }

    out[x_off] = pack_bf16x8(y);
  }
}

__global__ __launch_bounds__(kThreads) void update_conv_state_bf16x8_kernel(
    const uint4* __restrict__ qkv,         // [N, C8]
    uint4* __restrict__ conv_state,        // [max_seqs, 3, C8]
    const int32_t* __restrict__ q_offsets, // [B + 1]
    const int32_t* __restrict__ gdn_ids,   // [B]
    int C8) {
  int c8 = blockIdx.x * kThreads + threadIdx.x;
  if (c8 >= C8) return;

  int b = blockIdx.y;
  int slot = gdn_ids[b];
  if (slot < 0) return;

  int start = q_offsets[b];
  int end = q_offsets[b + 1];
  int q_len = end - start;
  if (q_len <= 0) return;

  int64_t s_off = static_cast<int64_t>(slot) * 3 * C8 + c8;
  uint4 s0, s1, s2;
  if (q_len >= 3) {
    s0 = qkv[static_cast<int64_t>(end - 3) * C8 + c8];
    s1 = qkv[static_cast<int64_t>(end - 2) * C8 + c8];
    s2 = qkv[static_cast<int64_t>(end - 1) * C8 + c8];
  } else if (q_len == 2) {
    s0 = conv_state[s_off + 2 * C8];
    s1 = qkv[static_cast<int64_t>(end - 2) * C8 + c8];
    s2 = qkv[static_cast<int64_t>(end - 1) * C8 + c8];
  } else {
    s0 = conv_state[s_off + 1 * C8];
    s1 = conv_state[s_off + 2 * C8];
    s2 = qkv[static_cast<int64_t>(end - 1) * C8 + c8];
  }
  conv_state[s_off + 0 * C8] = s0;
  conv_state[s_off + 1 * C8] = s1;
  conv_state[s_off + 2 * C8] = s2;
}

// ---------------------------------------------------------------------------
// Generic scalar fallback (fp32 / fp16 / unaligned C)
// ---------------------------------------------------------------------------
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
    const T* __restrict__ qkv,             // [N, C]
    const T* __restrict__ weight,          // [4, C]
    T* __restrict__ conv_state,            // [max_seqs, 3, C]
    const int32_t* __restrict__ q_offsets, // [B + 1]
    const int32_t* __restrict__ gdn_ids,   // [B]
    T* __restrict__ out,                   // [N, C]
    int C) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;

  int b = blockIdx.y;
  int slot = gdn_ids[b];
  if (slot < 0) return;

  int start = q_offsets[b];
  int end = q_offsets[b + 1];
  if (start >= end) return;

  float w0 = to_f32(weight[0 * C + c]);
  float w1 = to_f32(weight[1 * C + c]);
  float w2 = to_f32(weight[2 * C + c]);
  float w3 = to_f32(weight[3 * C + c]);

  int64_t s_off = static_cast<int64_t>(slot) * 3 * C + c;
  T raw_s0 = conv_state[s_off + 0 * C];
  T raw_s1 = conv_state[s_off + 1 * C];
  T raw_s2 = conv_state[s_off + 2 * C];
  float s0 = to_f32(raw_s0);
  float s1 = to_f32(raw_s1);
  float s2 = to_f32(raw_s2);

  for (int t = start; t < end; ++t) {
    int64_t x_off = static_cast<int64_t>(t) * C + c;
    T raw_x = qkv[x_off];
    float x = to_f32(raw_x);
    float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
    out[x_off] = from_f32<T>(fast_silu(acc));
    s0 = s1;
    s1 = s2;
    s2 = x;
    raw_s0 = raw_s1;
    raw_s1 = raw_s2;
    raw_s2 = raw_x;
  }

  conv_state[s_off + 0 * C] = raw_s0;
  conv_state[s_off + 1 * C] = raw_s1;
  conv_state[s_off + 2 * C] = raw_s2;
}

}  // namespace

torch::Tensor causal_conv1d(
    torch::Tensor qkv,
    torch::Tensor weight,
    torch::Tensor conv_state,
    torch::Tensor q_offsets,
    torch::Tensor gdn_ids,
    int64_t max_q_len) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous());
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous());
  TORCH_CHECK(conv_state.is_cuda() && conv_state.is_contiguous());
  TORCH_CHECK(q_offsets.is_cuda() && q_offsets.is_contiguous());
  TORCH_CHECK(gdn_ids.is_cuda() && gdn_ids.is_contiguous());
  TORCH_CHECK(qkv.dim() == 2 && weight.dim() == 2 && weight.size(0) == 4);
  TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == 3);

  int N = static_cast<int>(qkv.size(0));
  int C = static_cast<int>(qkv.size(1));
  int B = static_cast<int>(gdn_ids.size(0));
  TORCH_CHECK(weight.size(1) == C && conv_state.size(2) == C);

  auto out = torch::empty_like(qkv);
  if (B == 0 || C == 0 || N == 0) return out;

  auto stream = at::cuda::getCurrentCUDAStream();

  bool aligned16 = (
      (reinterpret_cast<uintptr_t>(qkv.data_ptr()) |
       reinterpret_cast<uintptr_t>(weight.data_ptr()) |
       reinterpret_cast<uintptr_t>(conv_state.data_ptr()) |
       reinterpret_cast<uintptr_t>(out.data_ptr())) & 15) == 0;

  if (qkv.scalar_type() == torch::kBFloat16 && (C % kVec == 0) && aligned16) {
    int C8 = C / kVec;
    int grid_x = (C8 + kThreads - 1) / kThreads;
    const auto* qkv_u4 = reinterpret_cast<const uint4*>(qkv.data_ptr());
    const auto* w_u4 = reinterpret_cast<const uint4*>(weight.data_ptr());
    auto* state_u4 = reinterpret_cast<uint4*>(conv_state.data_ptr());
    auto* out_u4 = reinterpret_cast<uint4*>(out.data_ptr());
    const auto* off_p = q_offsets.data_ptr<int32_t>();
    const auto* ids_p = gdn_ids.data_ptr<int32_t>();

    if (max_q_len == 1 && N == B) {
      dim3 grid(grid_x, B);
      conv1d_decode_bf16x8_kernel<<<grid, kThreads, 0, stream>>>(
          qkv_u4, w_u4, state_u4, ids_p, out_u4, C8);
    } else if (max_q_len <= kShortMaxQ) {
      dim3 grid(grid_x, B);
      conv1d_varlen_bf16x8_kernel<<<grid, kThreads, 0, stream>>>(
          qkv_u4, w_u4, state_u4, off_p, ids_p, out_u4, C8);
    } else {
      int num_tiles = static_cast<int>((max_q_len + kTileT - 1) / kTileT);
      dim3 grid(grid_x, num_tiles, B);
      conv1d_prefill_bf16x8_kernel<<<grid, kThreads, 0, stream>>>(
          qkv_u4, w_u4, state_u4, off_p, ids_p, out_u4, C8);
      dim3 state_grid(grid_x, B);
      update_conv_state_bf16x8_kernel<<<state_grid, kThreads, 0, stream>>>(
          qkv_u4, state_u4, off_p, ids_p, C8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  dim3 grid((C + 255) / 256, B);
  const auto* off_p = q_offsets.data_ptr<int32_t>();
  const auto* ids_p = gdn_ids.data_ptr<int32_t>();
  if (qkv.scalar_type() == torch::kFloat32) {
    conv1d_scalar_kernel<float><<<grid, 256, 0, stream>>>(
        qkv.data_ptr<float>(), weight.data_ptr<float>(),
        conv_state.data_ptr<float>(), off_p, ids_p, out.data_ptr<float>(), C);
  } else if (qkv.scalar_type() == torch::kBFloat16) {
    conv1d_scalar_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
        off_p, ids_p,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), C);
  } else if (qkv.scalar_type() == torch::kFloat16) {
    conv1d_scalar_kernel<__half><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(conv_state.data_ptr<at::Half>()),
        off_p, ids_p,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), C);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for causal_conv1d");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("causal_conv1d", &causal_conv1d, "Fused Causal Conv1d + SiLU");
}
