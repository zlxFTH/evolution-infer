#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kVec = 8;        // 8 x bf16 = 16 bytes (uint4 / LDG.128)
constexpr int kThreads = 256;  // 8 warps
constexpr int kMaxRegU4 = 4;   // Up to 4 * 256 * 8 = 8192 dims single-pass

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float smem[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
  if (wid == 0) v = warp_reduce_sum(v);
  if (threadIdx.x == 0) smem[0] = v;
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  return v;
}

__device__ __forceinline__ float fast_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (Qwen3.5: scale = 1.0 + weight) — single-pass register-cached
//    for D <= 8192 (covers D = 5120, 256, 128) with 128-bit uint4 loads/stores
// ---------------------------------------------------------------------------
template <bool kFusedAdd>
__global__ __launch_bounds__(kThreads) void rms_norm_bf16x8_kernel(
    const uint4* __restrict__ x,        // [M, D8]
    const uint4* __restrict__ residual, // [M, D8] (used when kFusedAdd)
    const uint4* __restrict__ weight,   // [D8]
    uint4* __restrict__ out,            // [M, D8]
    uint4* __restrict__ res_out,        // [M, D8] (used when kFusedAdd)
    int D8,
    float inv_D,
    float eps) {
  int row = blockIdx.x;
  int64_t row_off = static_cast<int64_t>(row) * D8;

  if (D8 <= kThreads * kMaxRegU4) {
    float buf[kMaxRegU4][8];
    float sq = 0.0f;
    int count = 0;
    #pragma unroll
    for (int k = 0; k < kMaxRegU4; ++k) {
      int idx = threadIdx.x + k * kThreads;
      if (idx < D8) {
        float xf[8];
        unpack_bf16x8(x[row_off + idx], xf);
        if constexpr (kFusedAdd) {
          float rf[8];
          unpack_bf16x8(residual[row_off + idx], rf);
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            rf[i] += xf[i];
            buf[k][i] = rf[i];
            sq = fmaf(rf[i], rf[i], sq);
          }
          res_out[row_off + idx] = pack_bf16x8(rf);
        } else {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            buf[k][i] = xf[i];
            sq = fmaf(xf[i], xf[i], sq);
          }
        }
        ++count;
      }
    }
    float rms = rsqrtf(block_reduce_sum(sq) * inv_D + eps);
    #pragma unroll
    for (int k = 0; k < kMaxRegU4; ++k) {
      if (k < count) {
        int idx = threadIdx.x + k * kThreads;
        float wf[8], yf[8];
        unpack_bf16x8(__ldg(weight + idx), wf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          yf[i] = buf[k][i] * rms * (1.0f + wf[i]);
        }
        out[row_off + idx] = pack_bf16x8(yf);
      }
    }
  } else {
    float sq = 0.0f;
    for (int idx = threadIdx.x; idx < D8; idx += kThreads) {
      float xf[8];
      unpack_bf16x8(x[row_off + idx], xf);
      if constexpr (kFusedAdd) {
        float rf[8];
        unpack_bf16x8(residual[row_off + idx], rf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          rf[i] += xf[i];
          sq = fmaf(rf[i], rf[i], sq);
        }
        res_out[row_off + idx] = pack_bf16x8(rf);
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
      }
    }
    float rms = rsqrtf(block_reduce_sum(sq) * inv_D + eps);
    const uint4* src = kFusedAdd ? res_out : x;
    for (int idx = threadIdx.x; idx < D8; idx += kThreads) {
      float xf[8], wf[8], yf[8];
      unpack_bf16x8(src[row_off + idx], xf);
      unpack_bf16x8(__ldg(weight + idx), wf);
      #pragma unroll
      for (int i = 0; i < 8; ++i) yf[i] = xf[i] * rms * (1.0f + wf[i]);
      out[row_off + idx] = pack_bf16x8(yf);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. RMSNormGated (plain weight, * silu(gate)) — 1 warp/row for D == 128
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void rms_norm_gated_d128_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, 128]
    const __nv_bfloat16* __restrict__ gate,    // [M, 128]
    const __nv_bfloat16* __restrict__ weight,  // [128]
    __nv_bfloat16* __restrict__ out,           // [M, 128]
    int M,
    float eps) {
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= M) return;

  int64_t off = static_cast<int64_t>(row) * 128 + lane * 4;
  uint2 raw_x = *reinterpret_cast<const uint2*>(x + off);
  uint2 raw_g = *reinterpret_cast<const uint2*>(gate + off);
  uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(weight + lane * 4));

  auto to_f4 = [](uint2 u) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 lo = __bfloat1622float2(p[0]);
    float2 hi = __bfloat1622float2(p[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
  };
  float4 xf = to_f4(raw_x);
  float4 gf = to_f4(raw_g);
  float4 wf = to_f4(raw_w);

  float sq = xf.x * xf.x + xf.y * xf.y + xf.z * xf.z + xf.w * xf.w;
  float rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);

  auto norm_mul = [&](float xv, float wv, float gv) {
    float n = __bfloat162float(__float2bfloat16(
        __bfloat162float(__float2bfloat16(xv * rms)) * wv));
    return n * fast_silu(gv);
  };
  uint2 out_u2;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u2);
  op[0] = __floats2bfloat162_rn(
      norm_mul(xf.x, wf.x, gf.x), norm_mul(xf.y, wf.y, gf.y));
  op[1] = __floats2bfloat162_rn(
      norm_mul(xf.z, wf.z, gf.z), norm_mul(xf.w, wf.w, gf.w));
  *reinterpret_cast<uint2*>(out + off) = out_u2;
}

// ---------------------------------------------------------------------------
// 3. Fused SiLU-and-Mul & Mul-Sigmoid — 128-bit uint4 vectorized
// ---------------------------------------------------------------------------
template <bool kSiLU>
__global__ __launch_bounds__(kThreads) void binary_gate_bf16x8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    uint4* __restrict__ out,
    int64_t n8) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= n8) return;

  float af[8], bf[8], yf[8];
  unpack_bf16x8(a[idx], af);
  unpack_bf16x8(b[idx], bf);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    yf[i] = kSiLU ? (fast_silu(af[i]) * bf[i]) : (af[i] * fast_sigmoid(bf[i]));
  }
  out[idx] = pack_bf16x8(yf);
}

__global__ __launch_bounds__(kThreads) void silu_and_mul_strided_bf16x8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    uint4* __restrict__ out,
    int64_t n8,
    int D8,
    int sa8,
    int sb8) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= n8) return;

  int64_t row = idx / D8;
  int col = static_cast<int>(idx % D8);
  float af[8], bf[8], yf[8];
  unpack_bf16x8(a[row * sa8 + col], af);
  unpack_bf16x8(b[row * sb8 + col], bf);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    yf[i] = fast_silu(af[i]) * bf[i];
  }
  out[idx] = pack_bf16x8(yf);
}

bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

}  // namespace

torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && weight.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16);
  int D = static_cast<int>(x.size(-1));
  int64_t M = x.numel() / D;
  TORCH_CHECK(D % kVec == 0 && weight.size(0) == D);
  auto out = torch::empty_like(x);
  if (M == 0) return out;

  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(weight.data_ptr()));
  auto stream = at::cuda::getCurrentCUDAStream();
  rms_norm_bf16x8_kernel<false><<<static_cast<unsigned int>(M), kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()), nullptr,
      reinterpret_cast<const uint4*>(weight.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()), nullptr,
      D / kVec, 1.0f / static_cast<float>(D), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous());
  TORCH_CHECK(residual.is_cuda() && residual.is_contiguous());
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16);
  int D = static_cast<int>(x.size(-1));
  int64_t M = x.numel() / D;
  TORCH_CHECK(D % kVec == 0 && weight.size(0) == D);
  auto out = torch::empty_like(x);
  auto res_out = torch::empty_like(residual);
  if (M == 0) return {out, res_out};

  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(residual.data_ptr()));
  auto stream = at::cuda::getCurrentCUDAStream();
  rms_norm_bf16x8_kernel<true><<<static_cast<unsigned int>(M), kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()),
      reinterpret_cast<const uint4*>(residual.data_ptr()),
      reinterpret_cast<const uint4*>(weight.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<uint4*>(res_out.data_ptr()),
      D / kVec, 1.0f / static_cast<float>(D), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, res_out};
}

torch::Tensor rms_norm_gated(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    double eps) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && gate.is_contiguous());
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.size(-1) == 128);
  int M = static_cast<int>(x.numel() / 128);
  auto out = torch::empty_like(x);
  if (M == 0) return out;

  auto stream = at::cuda::getCurrentCUDAStream();
  unsigned int blocks = static_cast<unsigned int>((M + 7) / 8);
  rms_norm_gated_d128_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      M, static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor silu_and_mul(torch::Tensor gate, torch::Tensor up) {
  TORCH_CHECK(gate.is_cuda() && up.is_cuda());
  TORCH_CHECK(gate.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(gate.sizes() == up.sizes());
  int64_t n = gate.numel();
  auto out = torch::empty(gate.sizes(), gate.options());
  if (n == 0) return out;

  auto stream = at::cuda::getCurrentCUDAStream();
  if (gate.is_contiguous() && up.is_contiguous()) {
    TORCH_CHECK(n % kVec == 0);
    int64_t n8 = n / kVec;
    unsigned int blocks = static_cast<unsigned int>((n8 + kThreads - 1) / kThreads);
    binary_gate_bf16x8_kernel<true><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate.data_ptr()),
        reinterpret_cast<const uint4*>(up.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()), n8);
  } else {
    TORCH_CHECK(gate.dim() == 2 && up.dim() == 2);
    TORCH_CHECK(gate.stride(1) == 1 && up.stride(1) == 1);
    int D = static_cast<int>(gate.size(1));
    int64_t sa = gate.stride(0);
    int64_t sb = up.stride(0);
    TORCH_CHECK(D % kVec == 0 && sa % kVec == 0 && sb % kVec == 0);
    TORCH_CHECK(is_aligned16(gate.data_ptr()) && is_aligned16(up.data_ptr()));
    int64_t n8 = n / kVec;
    unsigned int blocks = static_cast<unsigned int>((n8 + kThreads - 1) / kThreads);
    silu_and_mul_strided_bf16x8_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate.data_ptr()),
        reinterpret_cast<const uint4*>(up.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n8, D / kVec, static_cast<int>(sa / kVec), static_cast<int>(sb / kVec));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor mul_sigmoid(torch::Tensor x, torch::Tensor gate) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && gate.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16);
  int64_t n = x.numel();
  TORCH_CHECK(n == gate.numel() && (n % kVec == 0));
  auto out = torch::empty_like(x);
  if (n == 0) return out;

  int64_t n8 = n / kVec;
  unsigned int blocks = static_cast<unsigned int>((n8 + kThreads - 1) / kThreads);
  auto stream = at::cuda::getCurrentCUDAStream();
  binary_gate_bf16x8_kernel<false><<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()),
      reinterpret_cast<const uint4*>(gate.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()), n8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_norm", &rms_norm, "Fused RMSNorm (1 + weight)");
  m.def("fused_add_rms_norm", &fused_add_rms_norm, "Fused Residual Add + RMSNorm");
  m.def("rms_norm_gated", &rms_norm_gated, "Fused RMSNormGated (D=128)");
  m.def("silu_and_mul", &silu_and_mul, "Fused SiLU * Up");
  m.def("mul_sigmoid", &mul_sigmoid, "Fused X * Sigmoid(Gate)");
}
