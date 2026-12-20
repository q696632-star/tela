#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <type_traits>

namespace tela::kernels {

struct ReduceSum {
  template <class T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a + b;
  }
  template <class T>
  __device__ __forceinline__ static T identity() {
    return T(0);
  }
};

struct ReduceMax {
  __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
  __device__ __forceinline__ double operator()(double a, double b) const { return fmax(a, b); }
  template <class T>
  __device__ __forceinline__ static T identity() {
    if constexpr (std::is_same_v<T, float>) return -INFINITY;
    else return -static_cast<double>(INFINITY);
  }
};

template <class T, class Op>
__device__ __forceinline__ T warp_reduce(T val, Op op) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = op(val, __shfl_xor_sync(0xffffffffu, val, off));
  return val;
}

template <class T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
  return warp_reduce(val, ReduceSum{});
}

template <class T>
__device__ __forceinline__ T warp_reduce_max(T val) {
  return warp_reduce(val, ReduceMax{});
}

template <int kThreads, bool kReuseSync = true, class T, class Op>
__device__ __forceinline__ T block_reduce(T val, T* smem, Op op) {
  static_assert(kThreads > 0 && (kThreads % 32) == 0 && kThreads <= 1024);
  constexpr int k_warps = kThreads / 32;
  constexpr unsigned k_all_lanes = 0xffffffffu;
  val = warp_reduce(val, op);
  if constexpr (k_warps == 1) return val;
  constexpr int k_red =
      k_warps <= 2 ? 2 : (k_warps <= 4 ? 4 : (k_warps <= 8 ? 8 : (k_warps <= 16 ? 16 : 32)));
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  T out = (lane < k_warps) ? smem[lane] : Op::template identity<T>();
  if constexpr (kReuseSync) __syncthreads();
#pragma unroll
  for (int off = k_red >> 1; off > 0; off >>= 1) out = op(out, __shfl_xor_sync(k_all_lanes, out, off));
  return __shfl_sync(k_all_lanes, out, 0);
}

template <int kThreads, bool kReuseSync = true, class T>
__device__ __forceinline__ T block_reduce_sum(T val, T* smem) {
  return block_reduce<kThreads, kReuseSync>(val, smem, ReduceSum{});
}

template <int kThreads, bool kReuseSync = true, class T>
__device__ __forceinline__ T block_reduce_max(T val, T* smem) {
  return block_reduce<kThreads, kReuseSync>(val, smem, ReduceMax{});
}

}
