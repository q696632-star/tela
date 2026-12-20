// sm_70 fp16 attention —— staging 转换 / 行重排核。
//
// 这个文件放「数据搬运」类的核：dtype 转换（bf16 ↔ fp16 ↔ fp32）与行重排
// （上游 `Plan.order` / `Plan.inverse` 的行置换语义）。
//
// PR1 的 flash_sm70.cu 里有一份**裸拷贝**版的 bf16→fp16 / fp16→bf16 转换核，
// 它没有行重排能力（上游 `Args` 的行序在 PR3 才接进来）。这里提供带行重排的
// 完整版本；PR3 接上游时把 flash_sm70.cu 里那两个私有核换成本文件的实现。
//
// 布局约定（与 sol.h / 设计文档 §2.3 一致）：
//   行 = attention 行，列 = head * 128（row stride = heads * 128，head stride = 128）。
//   本文件的「行重排」是把 src 的第 i 行搬到 dst 的第 row_index[i] 行
//   （row_index 为 null 时退化成逐行拷贝）。

#include "sol.h"

#include <cuda_runtime.h>

namespace tela::attn::sol {
namespace {

__global__ void convert_bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src,
                                             __half* __restrict__ dst, long long rows,
                                             long long width, long long src_row_stride,
                                             long long dst_row_stride) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * width) return;
  const long long row = idx / width;
  const long long col = idx - row * width;
  dst[row * dst_row_stride + col] = __float2half(__bfloat162float(src[row * src_row_stride + col]));
}

__global__ void convert_fp16_to_bf16_kernel(const __half* __restrict__ src,
                                             __nv_bfloat16* __restrict__ dst, long long rows,
                                             long long width, long long src_row_stride,
                                             long long dst_row_stride) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * width) return;
  const long long row = idx / width;
  const long long col = idx - row * width;
  dst[row * dst_row_stride + col] = __nv_bfloat16(__half2float(src[row * src_row_stride + col]));
}

__global__ void convert_fp16_to_fp32_kernel(const __half* __restrict__ src, float* __restrict__ dst,
                                             long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  dst[idx] = __half2float(src[idx]);
}

__global__ void convert_fp32_to_fp16_kernel(const float* __restrict__ src, __half* __restrict__ dst,
                                             long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  dst[idx] = __float2half(src[idx]);
}

// 行重排（fp16）：dst[row_index[i]] = src[i]
__global__ void reorder_rows_fp16_kernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                         long long rows, long long width, long long src_row_stride,
                                         long long dst_row_stride, const int* __restrict__ row_index) {
  const long long row = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const long long dst_row = row_index ? row_index[row] : row;
  for (long long col = blockIdx.y * blockDim.y + threadIdx.y; col < width;
       col += blockDim.y * gridDim.y) {
    dst[dst_row * dst_row_stride + col] = src[row * src_row_stride + col];
  }
}

// 行重排（bf16）
__global__ void reorder_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                          __nv_bfloat16* __restrict__ dst, long long rows,
                                          long long width, long long src_row_stride,
                                          long long dst_row_stride, const int* __restrict__ row_index) {
  const long long row = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const long long dst_row = row_index ? row_index[row] : row;
  for (long long col = blockIdx.y * blockDim.y + threadIdx.y; col < width;
       col += blockDim.y * gridDim.y) {
    dst[dst_row * dst_row_stride + col] = src[row * src_row_stride + col];
  }
}

// fp16 → bf16 + 行置换（上游接线用）。
// 上游 Plan.order 是按 (head, row) 索引的（dense.cu:491 `order[h*rows + r]`），
// 所以这里要把扁平索引拆成 (r, h, col) 再查 row_index。
// dst[row_index[h*rows + r]] = bf16(src[r*width + h*128 + col])；
// row_index 为 null 时逐行拷贝。active_rows > 0 时跳过 engine 行号 >= active_rows 的行。
__global__ void convert_fp16_to_bf16_ordered_kernel(const __half* __restrict__ src,
                                                     __nv_bfloat16* __restrict__ dst, long long rows,
                                                     long long width, long long src_row_stride,
                                                     long long dst_row_stride,
                                                     const int* __restrict__ row_index, int active_rows) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * width) return;
  const long long row = idx / width;
  const long long col = idx - row * width;
  const long long h = col / kHeadDim;
  const long long c = col - h * kHeadDim;
  const long long dst_row = row_index ? row_index[h * rows + row] : row;
  if (active_rows > 0 && dst_row >= active_rows) return;
  dst[dst_row * dst_row_stride + h * kHeadDim + c] =
      __nv_bfloat16(__half2float(src[row * src_row_stride + h * kHeadDim + c]));
}

constexpr int kThreads = 256;

}  // namespace

void convert_bf16_to_fp16(const __nv_bfloat16* src, __half* dst, long long rows, long long width,
                          long long src_row_stride, long long dst_row_stride, cudaStream_t stream) {
  if (!src || !dst || rows <= 0 || width <= 0) return;
  const long long n = rows * width;
  convert_bf16_to_fp16_kernel<<<static_cast<int>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      src, dst, rows, width, src_row_stride, dst_row_stride);
}

void convert_fp16_to_bf16(const __half* src, __nv_bfloat16* dst, long long rows, long long width,
                          long long src_row_stride, long long dst_row_stride, cudaStream_t stream) {
  if (!src || !dst || rows <= 0 || width <= 0) return;
  const long long n = rows * width;
  convert_fp16_to_bf16_kernel<<<static_cast<int>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      src, dst, rows, width, src_row_stride, dst_row_stride);
}

void convert_fp16_to_bf16_ordered(const __half* src, __nv_bfloat16* dst, long long rows, long long width,
                                  long long src_row_stride, long long dst_row_stride, const int* row_index,
                                  int active_rows, cudaStream_t stream) {
  if (!src || !dst || rows <= 0 || width <= 0) return;
  const long long n = rows * width;
  convert_fp16_to_bf16_ordered_kernel<<<static_cast<int>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      src, dst, rows, width, src_row_stride, dst_row_stride, row_index, active_rows);
}

void convert_fp16_to_fp32(const __half* src, float* dst, long long n, cudaStream_t stream) {
  if (!src || !dst || n <= 0) return;
  convert_fp16_to_fp32_kernel<<<static_cast<int>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      src, dst, n);
}

void convert_fp32_to_fp16(const float* src, __half* dst, long long n, cudaStream_t stream) {
  if (!src || !dst || n <= 0) return;
  convert_fp32_to_fp16_kernel<<<static_cast<int>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      src, dst, n);
}

void reorder_rows_fp16(const __half* src, __half* dst, long long rows, long long width,
                       long long src_row_stride, long long dst_row_stride, const int* row_index,
                       cudaStream_t stream) {
  if (!src || !dst || rows <= 0 || width <= 0) return;
  const dim3 block(kThreads, 4);
  const dim3 grid(static_cast<unsigned>((rows + kThreads - 1) / kThreads),
                  static_cast<unsigned>((width + 3) / 4));
  reorder_rows_fp16_kernel<<<grid, block, 0, stream>>>(src, dst, rows, width, src_row_stride,
                                                       dst_row_stride, row_index);
}

void reorder_rows_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, long long rows, long long width,
                       long long src_row_stride, long long dst_row_stride, const int* row_index,
                       cudaStream_t stream) {
  if (!src || !dst || rows <= 0 || width <= 0) return;
  const dim3 block(kThreads, 4);
  const dim3 grid(static_cast<unsigned>((rows + kThreads - 1) / kThreads),
                  static_cast<unsigned>((width + 3) / 4));
  reorder_rows_bf16_kernel<<<grid, block, 0, stream>>>(src, dst, rows, width, src_row_stride,
                                                        dst_row_stride, row_index);
}

}  // namespace tela::attn::sol
