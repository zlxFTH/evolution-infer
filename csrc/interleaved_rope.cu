#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cmath>

namespace {

__global__ void interleaved_rope_bf16_kernel(
    const __nv_bfloat162* __restrict__ x,
    const int64_t* __restrict__ positions,
    __nv_bfloat162* __restrict__ out,
    int H,
    int half,
    float inv_log_base) {
  const int h = blockIdx.x;
  const int tok = blockIdx.y;
  const float pos = static_cast<float>(positions[tok]);
  const int64_t base_off = (static_cast<int64_t>(tok) * H + h) * half;

  for (int d = threadIdx.x; d < half; d += blockDim.x) {
    float ang = pos * expf(inv_log_base * static_cast<float>(d));
    float s, c;
    __sincosf(ang, &s, &c);
    float2 v = __bfloat1622float2(x[base_off + d]);
    float o0 = fmaf(v.x, c, -v.y * s);
    float o1 = fmaf(v.x, s,  v.y * c);
    out[base_off + d] = __floats2bfloat162_rn(o0, o1);
  }
}

__global__ void split_qkv_interleaved_rope_bf16_kernel(
    const __nv_bfloat162* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    __nv_bfloat162* __restrict__ q_out,
    __nv_bfloat162* __restrict__ k_out,
    __nv_bfloat162* __restrict__ v_out,
    int h_q,
    int h_kv,
    int half,
    float inv_log_base) {
  const int h = blockIdx.x;
  const int tok = blockIdx.y;
  const int tot_h = h_q + 2 * h_kv;
  const int64_t src_off = (static_cast<int64_t>(tok) * tot_h + h) * half;

  if (h >= h_q + h_kv) {
    const int hv = h - h_q - h_kv;
    const int64_t dst_off = (static_cast<int64_t>(tok) * h_kv + hv) * half;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
      v_out[dst_off + d] = qkv[src_off + d];
    }
    return;
  }

  const float pos = static_cast<float>(positions[tok]);
  __nv_bfloat162* dst;
  int64_t dst_off;
  if (h < h_q) {
    dst = q_out;
    dst_off = (static_cast<int64_t>(tok) * h_q + h) * half;
  } else {
    dst = k_out;
    dst_off = (static_cast<int64_t>(tok) * h_kv + (h - h_q)) * half;
  }

  for (int d = threadIdx.x; d < half; d += blockDim.x) {
    float ang = pos * expf(inv_log_base * static_cast<float>(d));
    float s, c;
    __sincosf(ang, &s, &c);
    float2 v = __bfloat1622float2(qkv[src_off + d]);
    float o0 = fmaf(v.x, c, -v.y * s);
    float o1 = fmaf(v.x, s,  v.y * c);
    dst[dst_off + d] = __floats2bfloat162_rn(o0, o1);
  }
}

inline int pick_threads(int half) {
  int t = ((half + 31) / 32) * 32;
  if (t < 32) t = 32;
  if (t > 256) t = 256;
  return t;
}

torch::Tensor interleaved_rope(
    torch::Tensor x,
    torch::Tensor positions,
    double base) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && x.dim() == 3);
  TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == torch::kInt64);
  TORCH_CHECK(positions.is_contiguous() && positions.dim() == 1);

  const int N = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  TORCH_CHECK(D % 2 == 0 && positions.size(0) == N);

  auto out = torch::empty_like(x);
  if (N == 0) return out;

  const int half = D / 2;
  const float inv_log_base = -std::log(static_cast<float>(base)) / half;
  dim3 grid(H, N);
  auto stream = at::cuda::getCurrentCUDAStream();
  interleaved_rope_bf16_kernel<<<grid, pick_threads(half), 0, stream>>>(
      reinterpret_cast<const __nv_bfloat162*>(x.data_ptr<at::BFloat16>()),
      positions.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat162*>(out.data_ptr<at::BFloat16>()),
      H, half, inv_log_base);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<torch::Tensor> split_qkv_interleaved_rope(
    torch::Tensor qkv,
    torch::Tensor positions,
    int64_t h_q,
    int64_t h_kv,
    double base) {
  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(qkv.is_contiguous() && qkv.dim() == 3);
  TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == torch::kInt64);
  TORCH_CHECK(positions.is_contiguous() && positions.dim() == 1);

  const int N = static_cast<int>(qkv.size(0));
  const int D = static_cast<int>(qkv.size(2));
  TORCH_CHECK(qkv.size(1) == h_q + 2 * h_kv && D % 2 == 0);
  TORCH_CHECK(positions.size(0) == N);

  auto opts = qkv.options();
  auto q = torch::empty({N, h_q, D}, opts);
  auto k = torch::empty({N, h_kv, D}, opts);
  auto v = torch::empty({N, h_kv, D}, opts);
  if (N == 0) return {q, k, v};

  const int half = D / 2;
  const float inv_log_base = -std::log(static_cast<float>(base)) / half;
  dim3 grid(static_cast<int>(h_q + 2 * h_kv), N);
  auto stream = at::cuda::getCurrentCUDAStream();
  split_qkv_interleaved_rope_bf16_kernel<<<
      grid, pick_threads(half), 0, stream>>>(
      reinterpret_cast<const __nv_bfloat162*>(qkv.data_ptr<at::BFloat16>()),
      positions.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat162*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat162*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat162*>(v.data_ptr<at::BFloat16>()),
      static_cast<int>(h_q), static_cast<int>(h_kv), half, inv_log_base);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, k, v};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("interleaved_rope", &interleaved_rope);
  m.def("split_qkv_interleaved_rope", &split_qkv_interleaved_rope);
}
