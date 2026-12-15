#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kD = 256;          // Full Attention head_dim
constexpr int kRot = 64;         // Partial RoPE rotary_dim
constexpr int kElems = kD / 32;  // 8 elements / lane (stride 32)

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// ---------------------------------------------------------------------------
// 5-in-1 Fused Attention Prep (D == 256, rotary_dim == 64, bf16):
//   - Splits packed qkv [N, (2*H_q + 2*H_kv) * 256]
//   - Writes gate_out [N, H_q * 256]
//   - Applies Qwen3.5 RMSNorm (1 + weight) + partial RoPE (first 64 dims)
//   - Scatters K and V directly into paged k_cache / v_cache at kv_slots
//   - Optionally writes contiguous k_out / v_out for ragged prefill
//
// Grid: (H_q + 2*H_kv, N), Block: 32 (1 warp per head)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32) void fused_qk_norm_rope_d256_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [N, (2*H_q + 2*H_kv)*256]
    const int64_t* __restrict__ positions,       // [N]
    const int64_t* __restrict__ kv_slots,        // [N]
    const float* __restrict__ cos_cache,         // [max_pos, 64]
    const float* __restrict__ sin_cache,         // [max_pos, 64]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [256]
    __nv_bfloat16* __restrict__ q_out,           // [N, H_q, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [N, H_q, 256]
    __nv_bfloat16* __restrict__ k_cache,         // [num_slots, H_kv, 256]
    __nv_bfloat16* __restrict__ v_cache,         // [num_slots, H_kv, 256]
    __nv_bfloat16* __restrict__ k_out,           // [N, H_kv, 256] or nullptr
    __nv_bfloat16* __restrict__ v_out,           // [N, H_kv, 256] or nullptr
    int H_q,
    int H_kv,
    float eps) {
  const int lane = threadIdx.x;  // 0..31
  const int h = blockIdx.x;      // 0..H_q+2*H_kv-1
  const int tok = blockIdx.y;    // 0..N-1
  const int64_t row_off =
      static_cast<int64_t>(tok) * (2 * H_q + 2 * H_kv) * kD;
  const int64_t slot = kv_slots[tok];

  if (h >= H_q + H_kv) {
    int hv = h - H_q - H_kv;
    const __nv_bfloat16* src = qkv + row_off + (2 * H_q + H_kv + hv) * kD;
    uint4 val = reinterpret_cast<const uint4*>(src)[lane];
    if (slot >= 0) {
      int64_t c_off = (slot * H_kv + hv) * kD;
      reinterpret_cast<uint4*>(v_cache + c_off)[lane] = val;
    }
    if (v_out != nullptr) {
      int64_t o_off = (static_cast<int64_t>(tok) * H_kv + hv) * kD;
      reinterpret_cast<uint4*>(v_out + o_off)[lane] = val;
    }
    return;
  }

  const bool is_q = (h < H_q);
  const __nv_bfloat16* src;
  const __nv_bfloat16* nw;
  if (is_q) {
    src = qkv + row_off + h * (2 * kD);
    nw = q_norm_w;
    int64_t o_off = (static_cast<int64_t>(tok) * H_q + h) * kD;
    reinterpret_cast<uint4*>(gate_out + o_off)[lane] =
        reinterpret_cast<const uint4*>(src + kD)[lane];
  } else {
    int hk = h - H_q;
    src = qkv + row_off + (2 * H_q + hk) * kD;
    nw = k_norm_w;
  }

  float v[kElems];
  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    float val = __bfloat162float(src[i * 32 + lane]);
    v[i] = val;
    sq = fmaf(val, val, sq);
  }
  float rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / static_cast<float>(kD)) + eps);

  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    float w = __bfloat162float(__ldg(nw + i * 32 + lane));
    v[i] = __bfloat162float(__float2bfloat16(v[i] * rms * (1.0f + w)));
  }

  int64_t pos = positions[tok];
  float c = __bfloat162float(__float2bfloat16(__ldg(cos_cache + pos * kRot + lane)));
  float s = __bfloat162float(__float2bfloat16(__ldg(sin_cache + pos * kRot + lane)));
  __nv_bfloat16 r0 = __float2bfloat16(fmaf(v[0], c, -v[1] * s));
  __nv_bfloat16 r1 = __float2bfloat16(fmaf(v[1], c,  v[0] * s));

  if (is_q) {
    __nv_bfloat16* dst = q_out + (static_cast<int64_t>(tok) * H_q + h) * kD;
    dst[lane] = r0;
    dst[32 + lane] = r1;
    #pragma unroll
    for (int i = 2; i < kElems; ++i) {
      dst[i * 32 + lane] = __float2bfloat16(v[i]);
    }
    return;
  }

  int hk = h - H_q;
  if (slot >= 0) {
    __nv_bfloat16* cdst = k_cache + (slot * H_kv + hk) * kD;
    cdst[lane] = r0;
    cdst[32 + lane] = r1;
    #pragma unroll
    for (int i = 2; i < kElems; ++i) {
      cdst[i * 32 + lane] = __float2bfloat16(v[i]);
    }
  }
  if (k_out != nullptr) {
    __nv_bfloat16* kdst = k_out + (static_cast<int64_t>(tok) * H_kv + hk) * kD;
    kdst[lane] = r0;
    kdst[32 + lane] = r1;
    #pragma unroll
    for (int i = 2; i < kElems; ++i) {
      kdst[i * 32 + lane] = __float2bfloat16(v[i]);
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_qk_norm_rope(
    torch::Tensor qkv,
    torch::Tensor positions,
    torch::Tensor kv_slots,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    int64_t H_q,
    int64_t H_kv,
    double eps,
    bool return_kv) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous());
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous());
  TORCH_CHECK(kv_slots.is_cuda() && kv_slots.is_contiguous());
  TORCH_CHECK(cos_cache.is_cuda() && cos_cache.is_contiguous());
  TORCH_CHECK(sin_cache.is_cuda() && sin_cache.is_contiguous());
  TORCH_CHECK(q_norm_w.is_cuda() && q_norm_w.is_contiguous());
  TORCH_CHECK(k_norm_w.is_cuda() && k_norm_w.is_contiguous());
  TORCH_CHECK(k_cache.is_cuda() && k_cache.is_contiguous());
  TORCH_CHECK(v_cache.is_cuda() && v_cache.is_contiguous());
  TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == (2 * H_q + 2 * H_kv) * kD);
  TORCH_CHECK(cos_cache.size(1) == kRot && sin_cache.size(1) == kRot);

  int N = static_cast<int>(qkv.size(0));
  auto opts = qkv.options();
  auto q_out = torch::empty({N, H_q, kD}, opts);
  auto gate_out = torch::empty({N, H_q * kD}, opts);
  auto k_out = return_kv ? torch::empty({N, H_kv, kD}, opts)
                         : torch::empty({0}, opts);
  auto v_out = return_kv ? torch::empty({N, H_kv, kD}, opts)
                         : torch::empty({0}, opts);
  if (N == 0) return {q_out, k_out, v_out, gate_out};

  dim3 grid(
      static_cast<unsigned int>(H_q + 2 * H_kv),
      static_cast<unsigned int>(N));
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_qk_norm_rope_d256_kernel<<<grid, 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()),
      positions.data_ptr<int64_t>(),
      kv_slots.data_ptr<int64_t>(),
      cos_cache.data_ptr<float>(),
      sin_cache.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(gate_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr<at::BFloat16>()),
      return_kv
          ? reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>())
          : nullptr,
      return_kv
          ? reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>())
          : nullptr,
      static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_out, k_out, v_out, gate_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_qk_norm_rope", &fused_qk_norm_rope,
        "Fused QKV Split + QK RMSNorm + Partial RoPE + KV Cache Store");
}
