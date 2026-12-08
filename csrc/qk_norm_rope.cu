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
// 4-in-1 Fused Attention Prep (D == 256, rotary_dim == 64, bf16):
//   - Splits packed q_gate [N, H_q, 512] -> contiguous q_out [N, H_q, 256]
//     and gate_out [N, H_q * 256] (zero chunk / reshape copy!)
//   - Applies Qwen3.5 RMSNorm (1 + weight) to Q and K
//   - Applies partial RoPE (first 64 dims) in-register (zero smem, zero sync,
//     zero torch.cat!)
//
// Grid: (H_q + H_kv, N), Block: 32 (1 warp per head)
// Lane tx owns elements {tx, tx+32, tx+64, ..., tx+224}:
//   - Coalesced 64B warp transactions across all 8 passes
//   - Lane tx holds BOTH r0 (idx tx) and r1 (idx tx + 32) for rotate_half!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32) void fused_qk_norm_rope_d256_kernel(
    const __nv_bfloat16* __restrict__ q_gate,    // [N, H_q, 512]
    const __nv_bfloat16* __restrict__ k_in,      // [N, H_kv, 256]
    const int64_t* __restrict__ positions,       // [N]
    const float* __restrict__ cos_cache,         // [max_pos, 64]
    const float* __restrict__ sin_cache,         // [max_pos, 64]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [256]
    __nv_bfloat16* __restrict__ q_out,           // [N, H_q, 256]
    __nv_bfloat16* __restrict__ k_out,           // [N, H_kv, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [N, H_q, 256]
    int H_q,
    int H_kv,
    float eps) {
  const int lane = threadIdx.x;  // 0..31
  const int h = blockIdx.x;      // 0..H_q+H_kv-1
  const int tok = blockIdx.y;    // 0..N-1
  const bool is_q = (h < H_q);

  const __nv_bfloat16* src;
  const __nv_bfloat16* nw;
  __nv_bfloat16* dst;
  if (is_q) {
    int64_t qg_off = (static_cast<int64_t>(tok) * H_q + h) * (2 * kD);
    int64_t o_off = (static_cast<int64_t>(tok) * H_q + h) * kD;
    src = q_gate + qg_off;
    nw = q_norm_w;
    dst = q_out + o_off;

    // Copy gate half [256..511] -> contiguous gate_out using 128-bit uint4
    const uint4* g_src = reinterpret_cast<const uint4*>(src + kD);
    uint4* g_dst = reinterpret_cast<uint4*>(gate_out + o_off);
    g_dst[lane] = g_src[lane];
  } else {
    int hk = h - H_q;
    int64_t k_off = (static_cast<int64_t>(tok) * H_kv + hk) * kD;
    src = k_in + k_off;
    nw = k_norm_w;
    dst = k_out + k_off;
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

  // Apply RMSNorm (1 + weight) to all 8 lanes; round to bf16 to match
  // q_norm -> apply_rope order
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    float w = __bfloat162float(__ldg(nw + i * 32 + lane));
    v[i] = __bfloat162float(__float2bfloat16(v[i] * rms * (1.0f + w)));
  }

  // Partial RoPE on dims [0..63]: lane holds r0 (dim lane) & r1 (dim lane+32)
  int64_t pos = positions[tok];
  float c = __bfloat162float(__float2bfloat16(__ldg(cos_cache + pos * kRot + lane)));
  float s = __bfloat162float(__float2bfloat16(__ldg(sin_cache + pos * kRot + lane)));
  float r0 = v[0];
  float r1 = v[1];
  dst[lane]      = __float2bfloat16(fmaf(r0, c, -r1 * s));
  dst[32 + lane] = __float2bfloat16(fmaf(r1, c,  r0 * s));

  // Pass-through dims [64..255]
  #pragma unroll
  for (int i = 2; i < kElems; ++i) {
    dst[i * 32 + lane] = __float2bfloat16(v[i]);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_qk_norm_rope(
    torch::Tensor q_gate,
    torch::Tensor k_in,
    torch::Tensor positions,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    double eps) {
  TORCH_CHECK(q_gate.is_cuda() && q_gate.is_contiguous());
  TORCH_CHECK(k_in.is_cuda() && k_in.is_contiguous());
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous());
  TORCH_CHECK(cos_cache.is_cuda() && cos_cache.is_contiguous());
  TORCH_CHECK(sin_cache.is_cuda() && sin_cache.is_contiguous());
  TORCH_CHECK(q_norm_w.is_cuda() && q_norm_w.is_contiguous());
  TORCH_CHECK(k_norm_w.is_cuda() && k_norm_w.is_contiguous());
  TORCH_CHECK(q_gate.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(q_gate.size(2) == 2 * kD && k_in.size(2) == kD);
  TORCH_CHECK(cos_cache.size(1) == kRot && sin_cache.size(1) == kRot);

  int N = static_cast<int>(q_gate.size(0));
  int H_q = static_cast<int>(q_gate.size(1));
  int H_kv = static_cast<int>(k_in.size(1));

  auto opts = q_gate.options();
  auto q_out = torch::empty({N, H_q, kD}, opts);
  auto k_out = torch::empty({N, H_kv, kD}, opts);
  auto gate_out = torch::empty({N, H_q * kD}, opts);
  if (N == 0) return {q_out, k_out, gate_out};

  dim3 grid(static_cast<unsigned int>(H_q + H_kv), static_cast<unsigned int>(N));
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_qk_norm_rope_d256_kernel<<<grid, 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_in.data_ptr<at::BFloat16>()),
      positions.data_ptr<int64_t>(),
      cos_cache.data_ptr<float>(),
      sin_cache.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(gate_out.data_ptr<at::BFloat16>()),
      H_q, H_kv, static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_out, k_out, gate_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_qk_norm_rope", &fused_qk_norm_rope,
        "Fused Q/Gate Split + QK RMSNorm + Partial RoPE (D=256, rot=64)");
}
