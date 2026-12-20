#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kD = 128;        // linear_head_dim
constexpr int kVec = 4;        // 4 floats per thread = float4 (LDG.128)
constexpr int kThreadsX = 32;  // 32 * 4 = 128 V-columns (1 warp)
constexpr int kThreadsY = 4;   // 4 warps * 32 K-rows = 128 K-rows
constexpr int kRowsPerWarp = kD / kThreadsY;  // 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float4 load_bf16x4_as_f4(const __nv_bfloat16* p) {
  uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 lo = __bfloat1622float2(p2[0]);
  float2 hi = __bfloat1622float2(p2[1]);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f4_as_bf16x4(
    __nv_bfloat16* p, float4 v) {
  uint2 raw;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&raw);
  p2[0] = __floats2bfloat162_rn(v.x, v.y);
  p2[1] = __floats2bfloat162_rn(v.z, v.w);
  *reinterpret_cast<uint2*>(p) = raw;
}

__device__ __forceinline__ float fast_silu(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

// ---------------------------------------------------------------------------
// Fused GDN Decode & Speculative Verify (D == 128, bf16 inputs, fp32 state)
//
// Fuses in a SINGLE kernel launch:
//   - Zero-copy Q/K/V indexing from packed qkv (GQA repeat_interleave free)
//   - Q/K L2-norm + scale (rsqrt(128))
//   - beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias), decay=exp(g)
//   - Register-resident recur_state[128, 128] across ALL q_len steps:
//       32 x LDG.128 at t=0, 32 x STG.128 at t=q_len-1
//   - Fused RMSNormGated(out, z, norm_weight, eps) -> bf16 [N, H_v * 128]
//
// Grid: (H_v, B), Block: (32, 4) = 128 threads
// ---------------------------------------------------------------------------
template <bool kDecodeSingle, bool kWriteOut>
__global__ __launch_bounds__(128) void fused_gdn_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [N, 2*qk_dim + v_dim]
    const __nv_bfloat16* __restrict__ z,           // [N, H_v * 128]
    const __nv_bfloat16* __restrict__ a,           // [N, H_v]
    const __nv_bfloat16* __restrict__ b_in,        // [N, H_v]
    const __nv_bfloat16* __restrict__ A_log,       // [H_v]
    const __nv_bfloat16* __restrict__ dt_bias,     // [H_v]
    const __nv_bfloat16* __restrict__ norm_weight, // [128]
    float* __restrict__ recur_state,               // [max_s, H_v, 128, 128]
    const int32_t* __restrict__ q_offsets,         // [B + 1]
    const int32_t* __restrict__ gdn_in_ids,        // [B]
    const int32_t* __restrict__ gdn_out_ids,       // [B]
    __nv_bfloat16* __restrict__ out,               // [N, H_v * 128]
    int H_kq,
    int H_v,
    int z_stride,
    int a_stride,
    int b_stride,
    float eps) {
  const int tx = threadIdx.x;  // 0..31 -> v columns [4*tx .. 4*tx+3]
  const int ty = threadIdx.y;  // 0..3  -> k rows    [32*ty .. 32*ty+31]
  const int h = blockIdx.x;    // 0..H_v-1
  const int seq = blockIdx.y;  // 0..B-1

  const int in_slot = gdn_in_ids[seq];
  const int out_slot = gdn_out_ids[seq];
  if (in_slot < 0 || out_slot < 0) return;

  int start, end;
  if constexpr (kDecodeSingle) {
    start = seq;
    end = seq + 1;
  } else {
    start = q_offsets[seq];
    end = q_offsets[seq + 1];
    if (start >= end) return;
  }

  const int repeat = H_v / H_kq;
  const int h_kq = h / repeat;
  const int qk_dim = H_kq * kD;
  const int v_dim = H_v * kD;
  const int conv_dim = 2 * qk_dim + v_dim;
  const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

  // Shared memory: q_hat[128], k_hat[128], SoA reduce[4][4][32] (0 bank
  // conflict), norm_weight[128] = 3.5 KB
  __shared__ float smem_q[kD];
  __shared__ float smem_k[kD];
  __shared__ float smem_red[4][kThreadsY][kThreadsX];
  __shared__ float smem_nw[kD];

  // Preload norm_weight[128] once (warp 0) + A_log/dt_bias scalars
  const float neg_exp_A = -__expf(__bfloat162float(__ldg(A_log + h)));
  const float dt_b = __bfloat162float(__ldg(dt_bias + h));
  if constexpr (kWriteOut) {
    if (ty == 0) {
      float4 nw = load_bf16x4_as_f4(norm_weight + tx * kVec);
      smem_nw[tx * 4 + 0] = nw.x;
      smem_nw[tx * 4 + 1] = nw.y;
      smem_nw[tx * 4 + 2] = nw.z;
      smem_nw[tx * 4 + 3] = nw.w;
    }
  }

  // State base for (slot, h) as float4 pointer: [128, 32] float4
  constexpr int kStrideF4 = kD / kVec;  // 32
  const float4* in_state_f4 = reinterpret_cast<const float4*>(
      recur_state + (static_cast<int64_t>(in_slot) * H_v + h) * (kD * kD));
  float4* out_state_f4 = reinterpret_cast<float4*>(
      recur_state + (static_cast<int64_t>(out_slot) * H_v + h) * (kD * kD));

  // Load 32 x float4 = 128 fp32 state entries into registers ONCE (streaming)
  float4 s[kRowsPerWarp];
  const int k_base = ty * kRowsPerWarp;
  #pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    s[i] = __ldcs(in_state_f4 + (k_base + i) * kStrideF4 + tx);
  }

  for (int t = start; t < end; ++t) {
    const __nv_bfloat16* qkv_t = qkv + static_cast<int64_t>(t) * conv_dim;

    // Warp 0 normalizes q[h_kq, 0..127], Warp 1 normalizes k[h_kq, 0..127]
    if constexpr (kWriteOut) {
      if (ty == 0) {
        float4 qv = load_bf16x4_as_f4(qkv_t + h_kq * kD + tx * kVec);
        float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float sum_sq = warp_reduce_sum(sq);
        float inv = rsqrtf(fmaxf(sum_sq, 1e-12f)) * q_scale;
        smem_q[tx * 4 + 0] = qv.x * inv;
        smem_q[tx * 4 + 1] = qv.y * inv;
        smem_q[tx * 4 + 2] = qv.z * inv;
        smem_q[tx * 4 + 3] = qv.w * inv;
      }
    }
    if (ty == 1) {
      float4 kv = load_bf16x4_as_f4(qkv_t + qk_dim + h_kq * kD + tx * kVec);
      float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
      float sum_sq = warp_reduce_sum(sq);
      float inv = rsqrtf(fmaxf(sum_sq, 1e-12f));
      smem_k[tx * 4 + 0] = kv.x * inv;
      smem_k[tx * 4 + 1] = kv.y * inv;
      smem_k[tx * 4 + 2] = kv.z * inv;
      smem_k[tx * 4 + 3] = kv.w * inv;
    }

    const float a_val = __bfloat162float(
        __ldg(a + static_cast<int64_t>(t) * a_stride + h));
    const float b_val = __bfloat162float(
        __ldg(b_in + static_cast<int64_t>(t) * b_stride + h));
    // Match Qwen3_5GatedDeltaNet: bf16 sigmoid before fp32 cast
    const float beta = __bfloat162float(
        __float2bfloat16(__fdividef(1.0f, 1.0f + __expf(-b_val))));
    const float decay = __expf(neg_exp_A * softplus_f32(a_val + dt_b));

    __syncthreads();

    // 1. Decay state & accumulate partial kv_mem = sum_k(s[k, v] * k_hat[k])
    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
      float kk = smem_k[k_base + i];
      s[i].x *= decay;
      s[i].y *= decay;
      s[i].z *= decay;
      s[i].w *= decay;
      kv0 = fmaf(s[i].x, kk, kv0);
      kv1 = fmaf(s[i].y, kk, kv1);
      kv2 = fmaf(s[i].z, kk, kv2);
      kv3 = fmaf(s[i].w, kk, kv3);
    }
    smem_red[0][ty][tx] = kv0;
    smem_red[1][ty][tx] = kv1;
    smem_red[2][ty][tx] = kv2;
    smem_red[3][ty][tx] = kv3;
    __syncthreads();

    // Sum 8 warp partials for kv_mem & compute delta = (v - kv_mem) * beta
    float4 vv = load_bf16x4_as_f4(qkv_t + 2 * qk_dim + h * kD + tx * kVec);
    float km0 = 0.0f, km1 = 0.0f, km2 = 0.0f, km3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kThreadsY; ++w) {
      km0 += smem_red[0][w][tx];
      km1 += smem_red[1][w][tx];
      km2 += smem_red[2][w][tx];
      km3 += smem_red[3][w][tx];
    }
    float d0 = (vv.x - km0) * beta;
    float d1 = (vv.y - km1) * beta;
    float d2 = (vv.z - km2) * beta;
    float d3 = (vv.w - km3) * beta;

    // 2. Outer-product state update + optional partial out = sum_k(s * q)
    const bool is_last = (t + 1 == end);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
      float kk = smem_k[k_base + i];
      s[i].x = fmaf(kk, d0, s[i].x);
      s[i].y = fmaf(kk, d1, s[i].y);
      s[i].z = fmaf(kk, d2, s[i].z);
      s[i].w = fmaf(kk, d3, s[i].w);
      if constexpr (kWriteOut) {
        float qq = smem_q[k_base + i];
        o0 = fmaf(s[i].x, qq, o0);
        o1 = fmaf(s[i].y, qq, o1);
        o2 = fmaf(s[i].z, qq, o2);
        o3 = fmaf(s[i].w, qq, o3);
      }
    }
    if constexpr (kWriteOut) {
      __syncthreads();
      smem_red[0][ty][tx] = o0;
      smem_red[1][ty][tx] = o1;
      smem_red[2][ty][tx] = o2;
      smem_red[3][ty][tx] = o3;
      __syncthreads();

      // 3. Warp 0 finishes out reduction + fused RMSNormGated -> bf16 out
      if (ty == 0) {
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kThreadsY; ++w) {
          sum0 += smem_red[0][w][tx];
          sum1 += smem_red[1][w][tx];
          sum2 += smem_red[2][w][tx];
          sum3 += smem_red[3][w][tx];
        }
        float x0 = __bfloat162float(__float2bfloat16(sum0));
        float x1 = __bfloat162float(__float2bfloat16(sum1));
        float x2 = __bfloat162float(__float2bfloat16(sum2));
        float x3 = __bfloat162float(__float2bfloat16(sum3));

        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        float mean_sq = warp_reduce_sum(sq) * (1.0f / static_cast<float>(kD));
        float rms = rsqrtf(mean_sq + eps);

        const int64_t z_off = static_cast<int64_t>(t) * z_stride + h * kD + tx * 4;
        const int64_t out_off = static_cast<int64_t>(t) * v_dim + h * kD + tx * 4;
        float4 zv = load_bf16x4_as_f4(z + z_off);

        float n0 = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(x0 * rms)) * smem_nw[tx * 4 + 0]));
        float n1 = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(x1 * rms)) * smem_nw[tx * 4 + 1]));
        float n2 = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(x2 * rms)) * smem_nw[tx * 4 + 2]));
        float n3 = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(x3 * rms)) * smem_nw[tx * 4 + 3]));
        store_f4_as_bf16x4(out + out_off, make_float4(
            n0 * fast_silu(zv.x), n1 * fast_silu(zv.y),
            n2 * fast_silu(zv.z), n3 * fast_silu(zv.w)));
      }
    }

    if constexpr (!kDecodeSingle) {
      if (!is_last) __syncthreads();
    }
  }

  if constexpr (!kDecodeSingle && kWriteOut) {
    // Adjacent shadows share the input; even a winner replays to the alternate.
    if (seq > 0 && gdn_in_ids[seq - 1] == in_slot) return;
  }
  // Hoisted final state writeback (streaming to avoid L2 thrashing)
  #pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    __stcs(out_state_f4 + (k_base + i) * kStrideF4 + tx, s[i]);
  }
}

}  // namespace

torch::Tensor fused_gdn_decode(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_weight,
    torch::Tensor recur_state,
    torch::Tensor q_offsets,
    torch::Tensor gdn_in_ids,
    torch::Tensor gdn_out_ids,
    int64_t H_kq,
    int64_t H_v,
    double eps,
    int64_t max_q_len,
    bool write_out) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous());
  if (write_out) {
    TORCH_CHECK(z.is_cuda() && z.dim() == 2 && z.stride(1) == 1 &&
                z.stride(0) % 4 == 0);
  }
  TORCH_CHECK(a.is_cuda() && a.dim() == 2 && a.stride(1) == 1);
  TORCH_CHECK(b.is_cuda() && b.dim() == 2 && b.stride(1) == 1);
  TORCH_CHECK(A_log.is_cuda() && A_log.is_contiguous());
  TORCH_CHECK(dt_bias.is_cuda() && dt_bias.is_contiguous());
  if (write_out) {
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous());
  }
  TORCH_CHECK(recur_state.is_cuda() && recur_state.is_contiguous());
  TORCH_CHECK(q_offsets.is_cuda() && q_offsets.is_contiguous());
  TORCH_CHECK(gdn_in_ids.is_cuda() && gdn_in_ids.is_contiguous());
  TORCH_CHECK(gdn_out_ids.is_cuda() && gdn_out_ids.is_contiguous());
  TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(recur_state.scalar_type() == torch::kFloat32);
  TORCH_CHECK(recur_state.size(2) == kD && recur_state.size(3) == kD);
  TORCH_CHECK(H_v % H_kq == 0);

  int N = static_cast<int>(qkv.size(0));
  int B = static_cast<int>(gdn_in_ids.size(0));
  auto out = write_out
      ? torch::empty({N, z.size(1)}, z.options())
      : torch::empty({0}, qkv.options());
  if (B == 0 || N == 0) return out;

  int z_stride = write_out ? static_cast<int>(z.stride(0)) : 0;
  int a_stride = static_cast<int>(a.stride(0));
  int b_stride = static_cast<int>(b.stride(0));

  dim3 block(kThreadsX, kThreadsY);
  dim3 grid(static_cast<unsigned int>(H_v), static_cast<unsigned int>(B));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* qkv_p =
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>());
  const __nv_bfloat16* z_p = write_out
      ? reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>())
      : nullptr;
  const auto* a_p =
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>());
  const auto* b_p =
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>());
  const auto* A_p =
      reinterpret_cast<const __nv_bfloat16*>(A_log.data_ptr<at::BFloat16>());
  const auto* dt_p =
      reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr<at::BFloat16>());
  const __nv_bfloat16* nw_p = write_out
      ? reinterpret_cast<const __nv_bfloat16*>(
            norm_weight.data_ptr<at::BFloat16>())
      : nullptr;
  auto* st_p = recur_state.data_ptr<float>();
  const auto* off_p = q_offsets.data_ptr<int32_t>();
  const auto* in_ids_p = gdn_in_ids.data_ptr<int32_t>();
  const auto* out_ids_p = gdn_out_ids.data_ptr<int32_t>();
  __nv_bfloat16* out_p = write_out
      ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
      : nullptr;

  bool single = (max_q_len == 1 && N == B);
  if (single && write_out) {
    fused_gdn_decode_kernel<true, true><<<grid, block, 0, stream>>>(
        qkv_p, z_p, a_p, b_p, A_p, dt_p, nw_p, st_p, off_p,
        in_ids_p, out_ids_p, out_p,
        static_cast<int>(H_kq), static_cast<int>(H_v),
        z_stride, a_stride, b_stride, static_cast<float>(eps));
  } else if (single && !write_out) {
    fused_gdn_decode_kernel<true, false><<<grid, block, 0, stream>>>(
        qkv_p, z_p, a_p, b_p, A_p, dt_p, nw_p, st_p, off_p,
        in_ids_p, out_ids_p, out_p,
        static_cast<int>(H_kq), static_cast<int>(H_v),
        z_stride, a_stride, b_stride, static_cast<float>(eps));
  } else if (!single && write_out) {
    fused_gdn_decode_kernel<false, true><<<grid, block, 0, stream>>>(
        qkv_p, z_p, a_p, b_p, A_p, dt_p, nw_p, st_p, off_p,
        in_ids_p, out_ids_p, out_p,
        static_cast<int>(H_kq), static_cast<int>(H_v),
        z_stride, a_stride, b_stride, static_cast<float>(eps));
  } else {
    fused_gdn_decode_kernel<false, false><<<grid, block, 0, stream>>>(
        qkv_p, z_p, a_p, b_p, A_p, dt_p, nw_p, st_p, off_p,
        in_ids_p, out_ids_p, out_p,
        static_cast<int>(H_kq), static_cast<int>(H_v),
        z_stride, a_stride, b_stride, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_gdn_decode", &fused_gdn_decode, "Fused GDN Decode + Gated Norm");
}
