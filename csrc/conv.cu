#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

using torch::Tensor;

// B 条序列拼成 qkv[N][C]，第 b 条占 [offsets[b], offsets[b+1]) 行。
// slot = gdn_in_ids[b] 读旧状态，out_slot = gdn_out_ids[b] 写新状态。
// weight[4][C] 按通道独立卷积，out[N][C] 保存 SiLU 后的结果。
constexpr int KERNEL_SIZE    = 4;
constexpr int HISTORY        = KERNEL_SIZE - 1;
constexpr int VEC            = 8;   // 16 字节的 uint4 能装 8 个 BF16
constexpr int THREADS        = 64;  // 每个 block 最多处理 64 × 8 个通道
constexpr int SCALAR_THREADS = 256;
constexpr int SHORT_LEN      = 32;  // 短序列的长度上限
constexpr int TILE           = 64;  // 长序列每 64 个 token 分一块

// 1. 单通道卷积。s0、s1、s2 从旧到新，x 是当前输入。
// __device__ 函数由 GPU 线程调用，__forceinline__ 要求编译器内联。
// fmaf(a, b, c) 用一次舍入计算 a*b+c。按从新到旧的顺序累加。
__device__ __forceinline__ float conv_silu(
    float s0, float s1, float s2, float x,
    float w0, float w1, float w2, float w3) {
  float acc = x * w3;
  acc = fmaf(s2, w2, acc);
  acc = fmaf(s1, w1, acc);
  acc = fmaf(s0, w0, acc);
  return acc / (1.0f + __expf(-acc));
}

// stride 是每行元素数。标量版为 C，向量版按 uint4 计为 C / 8。
__device__ __forceinline__ int64_t state_offset(int slot, int stride, int col) {
  return int64_t(slot) * HISTORY * stride + col;
}

// 2. 标量版。T 是 float、__half 或 __nv_bfloat16，统一转成 FP32 计算。
template <typename T>
__device__ __forceinline__ float to_f32(T x) { return float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x) { return T(x); }

// __global__ 标记 kernel。这里一个线程处理一条序列的一个通道。
// blockIdx.y 选序列，blockIdx.x 和 threadIdx.x 一起选通道。
// __restrict__ 告诉编译器各数组不重叠，方便它复用已读的数据。
template <typename T>
__global__ void conv1d_scalar_kernel(
    const T* __restrict__ qkv,
    const T* __restrict__ weight,
    T* __restrict__ conv_state,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ gdn_in_ids,
    const int32_t* __restrict__ gdn_out_ids,
    T* __restrict__ out,
    int in_stride,
    int out_stride) {
  int col = blockIdx.x * SCALAR_THREADS + threadIdx.x;
  if (col >= out_stride) return;
  int seq      = blockIdx.y;
  int in_slot  = gdn_in_ids[seq];
  int out_slot = gdn_out_ids[seq];
  if (in_slot < 0 || out_slot < 0) return;  // 这条序列没有分配状态槽

  int start = offsets[seq], end = offsets[seq + 1];
  if (start >= end) return;

  float w0 = to_f32(weight[col]);
  float w1 = to_f32(weight[out_stride + col]);
  float w2 = to_f32(weight[2 * out_stride + col]);
  float w3 = to_f32(weight[3 * out_stride + col]);

  // raw 保留原始输入用于写回，s 用 FP32 做卷积。
  T* in_state  = conv_state + state_offset(in_slot, out_stride, col);
  T* out_state = conv_state + state_offset(out_slot, out_stride, col);
  T raw0 = in_state[0];
  T raw1 = in_state[out_stride];
  T raw2 = in_state[2 * out_stride];
  float s0 = to_f32(raw0);
  float s1 = to_f32(raw1);
  float s2 = to_f32(raw2);

  // 数组按行展开。先转成 64 位再乘，避免大张量下标溢出。
  for (int t = start; t < end; ++t) {
    int64_t in_idx  = int64_t(t) * in_stride + col;
    int64_t out_idx = int64_t(t) * out_stride + col;
    T input         = qkv[in_idx];
    float x         = to_f32(input);
    out[out_idx] = from_f32<T>(conv_silu(s0, s1, s2, x, w0, w1, w2, w3));

    s0 = s1;
    s1 = s2;
    s2 = x;
    raw0 = raw1;
    raw1 = raw2;
    raw2 = input;
  }

  out_state[0]              = raw0;
  out_state[out_stride]     = raw1;
  out_state[2 * out_stride] = raw2;
}

// 3. 向量版。把连续 8 个 BF16 当作一个 uint4 读写，每次转换一对。
// #pragma unroll 让编译器展开固定次数的循环。
__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float* out) {
  const __nv_bfloat162* pairs = (const __nv_bfloat162*)&raw;
  #pragma unroll
  for (int i = 0; i < VEC / 2; ++i) {
    float2 pair = __bfloat1622float2(pairs[i]);
    out[2 * i]     = pair.x;
    out[2 * i + 1] = pair.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* in) {
  uint4 raw;
  __nv_bfloat162* pairs = (__nv_bfloat162*)&raw;
  #pragma unroll
  for (int i = 0; i < VEC / 2; ++i) {
    pairs[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  return raw;
}

// 同时维护 8 个单通道滑窗。每次 step 读一行，算出结果后窗口右移。
// 权重只加载一次。__ldg 用于读取内核运行期间不会变的数据。
struct ConvWindow {
  float w0[VEC], w1[VEC], w2[VEC], w3[VEC];
  float s0[VEC], s1[VEC], s2[VEC];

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
    float x[VEC], y[VEC];
    unpack_bf16x8(input, x);
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      y[i] = conv_silu(
          s0[i], s1[i], s2[i], x[i], w0[i], w1[i], w2[i], w3[i]);
      s0[i] = s1[i];
      s1[i] = s2[i];
      s2[i] = x[i];
    }
    return pack_bf16x8(y);
  }
};

// 4. Decode。每条序列恰好一个 token，序列号就是输入行号。
// __launch_bounds__ 告诉编译器每个 block 的线程上限，帮助分配寄存器。
__global__ __launch_bounds__(THREADS) void conv1d_decode_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    const uint4* __restrict__ weight,
    uint4* __restrict__ conv_state,
    const int32_t* __restrict__ gdn_in_ids,
    const int32_t* __restrict__ gdn_out_ids,
    uint4* __restrict__ out,
    int in_stride,
    int out_stride) {
  int col = blockIdx.x * THREADS + threadIdx.x;
  if (col >= out_stride) return;
  int seq      = blockIdx.y;
  int in_slot  = gdn_in_ids[seq];
  int out_slot = gdn_out_ids[seq];
  if (in_slot < 0 || out_slot < 0) return;

  ConvWindow window;
  window.load_weights(weight + col, out_stride);
  uint4* in_state  = conv_state + state_offset(in_slot, out_stride, col);
  uint4* out_state = conv_state + state_offset(out_slot, out_stride, col);
  uint4 raw0 = in_state[0];
  uint4 raw1 = in_state[out_stride];
  uint4 raw2 = in_state[2 * out_stride];
  window.load_history(raw0, raw1, raw2);

  int64_t in_idx  = int64_t(seq) * in_stride + col;
  int64_t out_idx = int64_t(seq) * out_stride + col;
  uint4 input     = qkv[in_idx];

  out_state[0]              = raw1;
  out_state[out_stride]     = raw2;
  out_state[2 * out_stride] = input;
  out[out_idx]              = window.step(input);
}

// 5. 短序列。与标量版一样顺序扫描，每条序列只读写一次全局状态。
__global__ __launch_bounds__(THREADS) void conv1d_varlen_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    const uint4* __restrict__ weight,
    uint4* __restrict__ conv_state,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ gdn_in_ids,
    const int32_t* __restrict__ gdn_out_ids,
    uint4* __restrict__ out,
    int in_stride,
    int out_stride) {
  int col = blockIdx.x * THREADS + threadIdx.x;
  if (col >= out_stride) return;
  int seq      = blockIdx.y;
  int in_slot  = gdn_in_ids[seq];
  int out_slot = gdn_out_ids[seq];
  if (in_slot < 0 || out_slot < 0) return;

  int start = offsets[seq], end = offsets[seq + 1];
  if (start >= end) return;

  ConvWindow window;
  window.load_weights(weight + col, out_stride);
  uint4* in_state  = conv_state + state_offset(in_slot, out_stride, col);
  uint4* out_state = conv_state + state_offset(out_slot, out_stride, col);
  uint4 raw0 = in_state[0];
  uint4 raw1 = in_state[out_stride];
  uint4 raw2 = in_state[2 * out_stride];
  window.load_history(raw0, raw1, raw2);

  // window 算卷积，raw 保存最近 3 行 BF16，写回时不用重新转换。
  for (int t = start; t < end; ++t) {
    int64_t in_idx  = int64_t(t) * in_stride + col;
    int64_t out_idx = int64_t(t) * out_stride + col;
    uint4 input     = qkv[in_idx];
    out[out_idx] = window.step(input);

    raw0 = raw1;
    raw1 = raw2;
    raw2 = input;
  }

  out_state[0]              = raw0;
  out_state[out_stride]     = raw1;
  out_state[2 * out_stride] = raw2;
}

// 6. 长序列。grid 多了一维，y 选时间块，z 选序列。
// 同一条序列的多个块并行计算，等它们都结束后再单独写回状态。
__global__ __launch_bounds__(THREADS) void conv1d_prefill_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    const uint4* __restrict__ weight,
    const uint4* __restrict__ conv_state,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ gdn_in_ids,
    uint4* __restrict__ out,
    int in_stride,
    int out_stride) {
  int col = blockIdx.x * THREADS + threadIdx.x;
  if (col >= out_stride) return;
  int seq  = blockIdx.z;
  int slot = gdn_in_ids[seq];
  if (slot < 0) return;

  int start = offsets[seq] + blockIdx.y * TILE;
  if (start >= offsets[seq + 1]) return;
  int end = min(start + TILE, offsets[seq + 1]);

  ConvWindow window;
  window.load_weights(weight + col, out_stride);

  // 首块接上缓存，其余块直接读块起点前的 3 行，无需等待前一块。
  const uint4* history;
  int hist_stride;
  if (blockIdx.y == 0) {
    history     = conv_state + state_offset(slot, out_stride, col);
    hist_stride = out_stride;
  } else {
    history     = qkv + int64_t(start - HISTORY) * in_stride + col;
    hist_stride = in_stride;
  }
  window.load_history(
      __ldg(history),
      __ldg(history + hist_stride),
      __ldg(history + 2 * hist_stride));

  for (int t = start; t < end; ++t) {
    int64_t in_idx  = int64_t(t) * in_stride + col;
    int64_t out_idx = int64_t(t) * out_stride + col;
    out[out_idx] = window.step(__ldg(qkv + in_idx));
  }
}

// 同一批里可能有不足 3 个 token 的序列，缺的行从旧状态末尾补齐。
__global__ __launch_bounds__(THREADS) void update_conv_state_bf16x8_kernel(
    const uint4* __restrict__ qkv,
    uint4* __restrict__ conv_state,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ gdn_in_ids,
    const int32_t* __restrict__ gdn_out_ids,
    int in_stride,
    int out_stride) {
  int col = blockIdx.x * THREADS + threadIdx.x;
  if (col >= out_stride) return;
  int seq      = blockIdx.y;
  int in_slot  = gdn_in_ids[seq];
  int out_slot = gdn_out_ids[seq];
  if (in_slot < 0 || out_slot < 0) return;

  int start = offsets[seq], end = offsets[seq + 1];
  if (start >= end) return;

  // 旧状态 [a,b,c] 加新输入 [x,y]，写回 [c,x,y]。从前往后写避免覆盖。
  uint4* in_state  = conv_state + state_offset(in_slot, out_stride, col);
  uint4* out_state = conv_state + state_offset(out_slot, out_stride, col);
  #pragma unroll
  for (int i = 0; i < HISTORY; ++i) {
    int t = end - HISTORY + i;
    if (t < start) {
      int len = end - start;
      out_state[i * out_stride] = in_state[(len + i) * out_stride];
    } else {
      out_state[i * out_stride] = qkv[int64_t(t) * in_stride + col];
    }
  }
}

// 7. Python 入口。根据数据类型、地址对齐和最长序列长度选择 kernel。
bool aligned_for_uint4(const Tensor& tensor) {
  return uintptr_t(tensor.data_ptr()) % alignof(uint4) == 0;
}

Tensor conv(
    Tensor qkv, Tensor weight, Tensor conv_state,
    Tensor offsets, Tensor gdn_in_ids, Tensor gdn_out_ids, int64_t max_len) {
  TORCH_CHECK(qkv.dim() == 2 && qkv.stride(1) == 1);
  int N = int(qkv.size(0));
  int C = int(qkv.size(1));
  int B = int(gdn_in_ids.size(0));
  int in_stride = int(qkv.stride(0));

  Tensor out = torch::empty({N, C}, qkv.options());
  if (B == 0 || C == 0 || N == 0) return out;

  auto stream = at::cuda::getCurrentCUDAStream();
  const int32_t* offsets_ptr = offsets.data_ptr<int32_t>();
  const int32_t* in_slots    = gdn_in_ids.data_ptr<int32_t>();
  const int32_t* out_slots   = gdn_out_ids.data_ptr<int32_t>();

  // 首地址 16 字节对齐且 C/in_stride 是 8 的倍数，才能逐行用 uint4 读写 BF16。
  bool vectorized =
      qkv.scalar_type() == torch::kBFloat16 && C % VEC == 0 &&
      in_stride % VEC == 0 && aligned_for_uint4(qkv) &&
      aligned_for_uint4(weight) && aligned_for_uint4(conv_state) &&
      aligned_for_uint4(out);

  // <<<grid, 线程数, 动态共享内存字节数, stream>>> 启动 kernel。
  if (vectorized) {
    int in_stride8  = in_stride / VEC;
    int out_stride8 = C / VEC;
    int blocks      = (out_stride8 + THREADS - 1) / THREADS;
    dim3 grid(blocks, B);

    const uint4* input = (const uint4*)qkv.data_ptr();
    const uint4* w     = (const uint4*)weight.data_ptr();
    uint4* state       = (uint4*)conv_state.data_ptr();
    uint4* output      = (uint4*)out.data_ptr();

    if (max_len == 1 && N == B) {
      conv1d_decode_bf16x8_kernel<<<grid, THREADS, 0, stream>>>(
          input, w, state, in_slots, out_slots, output, in_stride8, out_stride8);
    } else if (max_len <= SHORT_LEN) {
      conv1d_varlen_bf16x8_kernel<<<grid, THREADS, 0, stream>>>(
          input, w, state, offsets_ptr, in_slots, out_slots, output,
          in_stride8, out_stride8);
    } else {
      int tiles = (max_len + TILE - 1) / TILE;
      dim3 tile_grid(blocks, tiles, B);
      conv1d_prefill_bf16x8_kernel<<<tile_grid, THREADS, 0, stream>>>(
          input, w, state, offsets_ptr, in_slots, output,
          in_stride8, out_stride8);

      // 同一个 stream 上按顺序执行，所有块读完旧状态后才写回。
      update_conv_state_bf16x8_kernel<<<grid, THREADS, 0, stream>>>(
          input, state, offsets_ptr, in_slots, out_slots,
          in_stride8, out_stride8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  // 标量版。PyTorch 和 CUDA 的半精度类型名字不同，底层数据不用复制。
  int blocks = (C + SCALAR_THREADS - 1) / SCALAR_THREADS;
  dim3 grid(blocks, B);
  if (qkv.scalar_type() == torch::kFloat32) {
    conv1d_scalar_kernel<float><<<grid, SCALAR_THREADS, 0, stream>>>(
        qkv.data_ptr<float>(), weight.data_ptr<float>(),
        conv_state.data_ptr<float>(), offsets_ptr, in_slots, out_slots,
        out.data_ptr<float>(), in_stride, C);
  } else if (qkv.scalar_type() == torch::kBFloat16) {
    using bf16 = __nv_bfloat16;
    conv1d_scalar_kernel<bf16><<<grid, SCALAR_THREADS, 0, stream>>>(
        (bf16*)qkv.data_ptr<at::BFloat16>(),
        (bf16*)weight.data_ptr<at::BFloat16>(),
        (bf16*)conv_state.data_ptr<at::BFloat16>(), offsets_ptr,
        in_slots, out_slots,
        (bf16*)out.data_ptr<at::BFloat16>(), in_stride, C);
  } else if (qkv.scalar_type() == torch::kFloat16) {
    using fp16 = __half;
    conv1d_scalar_kernel<fp16><<<grid, SCALAR_THREADS, 0, stream>>>(
        (fp16*)qkv.data_ptr<at::Half>(),
        (fp16*)weight.data_ptr<at::Half>(),
        (fp16*)conv_state.data_ptr<at::Half>(), offsets_ptr,
        in_slots, out_slots,
        (fp16*)out.data_ptr<at::Half>(), in_stride, C);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for conv");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("conv", &conv, "Fused Causal Conv1d + SiLU");
}
