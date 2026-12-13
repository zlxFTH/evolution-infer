#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cmath>

namespace {

constexpr float kLn2 = 0.693147180559945309417f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <int kD>
__global__ __launch_bounds__(32) void local_attn_merge_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ o_ctx,
    const float* __restrict__ lse_ctx,
    const bool* __restrict__ mask,
    __nv_bfloat16* __restrict__ out,
    int S,
    int H_q,
    int H_kv,
    int repeat,
    int mode) {
  constexpr int kElems = kD / 32;
  const float scale = rsqrtf(static_cast<float>(kD));

  const int lane  = threadIdx.x;
  const int h_q   = blockIdx.x;
  const int qi    = blockIdx.y;
  const int b     = blockIdx.z;
  const int h_kv  = h_q / repeat;
  const int tok_q = b * S + qi;

  const int64_t q_off = (static_cast<int64_t>(tok_q) * H_q + h_q) * kD;
  const __nv_bfloat16* q_ptr  = q + q_off;
  const __nv_bfloat16* oc_ptr = o_ctx + q_off;
  __nv_bfloat16* out_ptr      = out + q_off;

  float q_reg[kElems];
  float acc[kElems];
  #pragma unroll
  for (int r = 0; r < kElems; ++r) {
    q_reg[r] = __bfloat162float(q_ptr[r * 32 + lane]) * scale;
    acc[r]   = __bfloat162float(oc_ptr[r * 32 + lane]);
  }
  float m = lse_ctx[static_cast<int64_t>(tok_q) * H_q + h_q] * kLn2;
  float l = 1.0f;

  const int k_end = (mode == 1) ? (qi + 1) : S;
  const bool* mask_row = (mode == 2) ? (mask + qi * S) : nullptr;
  const int64_t kv_base = (static_cast<int64_t>(b) * S * H_kv + h_kv) * kD;
  const int64_t kv_step = static_cast<int64_t>(H_kv) * kD;

  for (int kj = 0; kj < k_end; ++kj) {
    if (mode == 2 && !mask_row[kj]) continue;
    const __nv_bfloat16* k_ptr = k_blk + kv_base + kj * kv_step;
    const __nv_bfloat16* v_ptr = v_blk + kv_base + kj * kv_step;

    float dot = 0.0f;
    #pragma unroll
    for (int r = 0; r < kElems; ++r) {
      dot = fmaf(q_reg[r], __bfloat162float(k_ptr[r * 32 + lane]), dot);
    }
    float sc    = warp_reduce_sum(dot);
    float m_new = fmaxf(m, sc);
    float alpha = expf(m - m_new);
    float beta  = expf(sc - m_new);
    l = fmaf(l, alpha, beta);
    #pragma unroll
    for (int r = 0; r < kElems; ++r) {
      acc[r] = fmaf(
          acc[r], alpha, beta * __bfloat162float(v_ptr[r * 32 + lane]));
    }
    m = m_new;
  }

  float inv_l = 1.0f / l;
  #pragma unroll
  for (int r = 0; r < kElems; ++r) {
    out_ptr[r * 32 + lane] = __float2bfloat16(acc[r] * inv_l);
  }
}

torch::Tensor local_attn_merge(
    torch::Tensor q,
    torch::Tensor k_blk,
    torch::Tensor v_blk,
    torch::Tensor o_ctx,
    torch::Tensor lse_ctx,
    torch::Tensor mask,
    int64_t B,
    int64_t S,
    int64_t mode) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(q.is_contiguous() && k_blk.is_contiguous() && v_blk.is_contiguous());
  TORCH_CHECK(o_ctx.is_contiguous() && lse_ctx.is_contiguous());
  TORCH_CHECK(lse_ctx.scalar_type() == torch::kFloat32);

  const int H_q  = static_cast<int>(q.size(1));
  const int D    = static_cast<int>(q.size(2));
  const int H_kv = static_cast<int>(k_blk.size(1));
  TORCH_CHECK(q.size(0) == B * S && H_q % H_kv == 0);
  const int repeat = H_q / H_kv;

  const bool* mask_ptr = nullptr;
  if (mode == 2) {
    TORCH_CHECK(mask.is_cuda() && mask.scalar_type() == torch::kBool);
    TORCH_CHECK(mask.is_contiguous() && mask.size(0) == S && mask.size(1) == S);
    mask_ptr = mask.data_ptr<bool>();
  }

  auto out = torch::empty_like(q);
  if (B == 0 || S == 0) return out;

  dim3 grid(H_q, static_cast<int>(S), static_cast<int>(B));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* qp  = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
  auto* kp  = reinterpret_cast<const __nv_bfloat16*>(k_blk.data_ptr<at::BFloat16>());
  auto* vp  = reinterpret_cast<const __nv_bfloat16*>(v_blk.data_ptr<at::BFloat16>());
  auto* ocp = reinterpret_cast<const __nv_bfloat16*>(o_ctx.data_ptr<at::BFloat16>());
  auto* lp  = lse_ctx.data_ptr<float>();
  auto* op  = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (D == 64) {
    local_attn_merge_bf16_kernel<64><<<grid, 32, 0, stream>>>(
        qp, kp, vp, ocp, lp, mask_ptr, op,
        static_cast<int>(S), H_q, H_kv, repeat, static_cast<int>(mode));
  } else if (D == 128) {
    local_attn_merge_bf16_kernel<128><<<grid, 32, 0, stream>>>(
        qp, kp, vp, ocp, lp, mask_ptr, op,
        static_cast<int>(S), H_q, H_kv, repeat, static_cast<int>(mode));
  } else if (D == 256) {
    local_attn_merge_bf16_kernel<256><<<grid, 32, 0, stream>>>(
        qp, kp, vp, ocp, lp, mask_ptr, op,
        static_cast<int>(S), H_q, H_kv, repeat, static_cast<int>(mode));
  } else {
    TORCH_CHECK(false, "local_attn_merge supports head_dim in {64, 128, 256}");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("local_attn_merge", &local_attn_merge);
}
