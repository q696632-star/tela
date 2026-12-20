#pragma once

#include "core/check.h"
#include "kernels/common/launch.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::kernels {

namespace detail {

constexpr std::uint32_t k_philox_m0 = 0xD2511F53u;
constexpr std::uint32_t k_philox_m1 = 0xCD9E8D57u;
constexpr std::uint32_t k_philox_w0 = 0x9E3779B9u;
constexpr std::uint32_t k_philox_w1 = 0xBB67AE85u;
constexpr float k_2pow32_inv = 2.3283064e-10f;
constexpr float k_2pow32_inv_2pi = 2.3283064e-10f * 6.2831855f;

__host__ __device__ __forceinline__ std::uint32_t mulhi_u32(std::uint32_t a, std::uint32_t b) {
#ifdef __CUDA_ARCH__
  return __umulhi(a, b);
#else
  return static_cast<std::uint32_t>((static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b)) >> 32);
#endif
}

__host__ __device__ __forceinline__ uint4 philox4x32_10_eval(uint4 ctr, uint2 key) {
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const std::uint32_t hi0 = mulhi_u32(k_philox_m0, ctr.x);
    const std::uint32_t lo0 = k_philox_m0 * ctr.x;
    const std::uint32_t hi1 = mulhi_u32(k_philox_m1, ctr.z);
    const std::uint32_t lo1 = k_philox_m1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (round < 9) {
      key.x += k_philox_w0;
      key.y += k_philox_w1;
    }
  }
  return ctr;
}

__host__ __device__ __forceinline__ void philox_add_ctr(uint4& ctr, std::uint64_t inc) {
  const std::uint32_t lo = static_cast<std::uint32_t>(inc);
  const std::uint32_t hi = static_cast<std::uint32_t>(inc >> 32);
  ctr.x += lo;
  const std::uint32_t c0 = (ctr.x < lo) ? 1u : 0u;
  const std::uint32_t prev_y = ctr.y;
  ctr.y += hi + c0;
  const std::uint32_t c1 = (ctr.y < prev_y || (c0 && hi == 0xFFFFFFFFu)) ? 1u : 0u;
  if (c1) {
    ctr.z += 1u;
    if (ctr.z == 0u) ctr.w += 1u;
  }
}

__device__ __forceinline__ float2 philox_box_muller(std::uint32_t x, std::uint32_t y) {
  const float u = static_cast<float>(x) * k_2pow32_inv + (k_2pow32_inv * 0.5f);
  const float v = static_cast<float>(y) * k_2pow32_inv_2pi + (k_2pow32_inv_2pi * 0.5f);
  const float s = sqrtf(-2.0f * logf(u));
  float sn = 0.0f;
  float cs = 0.0f;
  __sincosf(v, &sn, &cs);
  return make_float2(sn * s, cs * s);
}

__device__ __forceinline__ float4 normal4_from_u4(uint4 u) {
  const float2 a = philox_box_muller(u.x, u.y);
  const float2 b = philox_box_muller(u.z, u.w);
  return make_float4(a.x, a.y, b.x, b.y);
}

template <int k_block = 256>
__global__ void __launch_bounds__(k_block, 4)
normal_philox_kernel(float* __restrict__ out, std::size_t count, std::uint64_t seed, std::uint64_t offset) {
  const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * k_block + threadIdx.x;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * k_block;
  const std::uint64_t step = stride * 4u;
  const std::uint64_t rounded = ((static_cast<std::uint64_t>(count) - 1u) / step + 1u) * step;

  const uint2 key = make_uint2(static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
  uint4 ctr = make_uint4(0u, 0u, static_cast<std::uint32_t>(idx), static_cast<std::uint32_t>(idx >> 32));
  const std::uint32_t phase = static_cast<std::uint32_t>(offset & 3u);
  philox_add_ctr(ctr, offset >> 2);

  uint4 cur = philox4x32_10_eval(ctr, key);
  for (std::uint64_t linear = idx; linear < rounded; linear += step) {
    uint4 words = cur;
    const bool need_next = (phase != 0u) || (linear + step < rounded);
    uint4 nxt{};
    if (need_next) {
      philox_add_ctr(ctr, 1u);
      nxt = philox4x32_10_eval(ctr, key);
    }
    if (phase == 1u) words = make_uint4(cur.y, cur.z, cur.w, nxt.x);
    else if (phase == 2u) words = make_uint4(cur.z, cur.w, nxt.x, nxt.y);
    else if (phase == 3u) words = make_uint4(cur.w, nxt.x, nxt.y, nxt.z);
    cur = nxt;

    const float4 r = normal4_from_u4(words);
    if (linear < count) out[linear] = r.x;
    if (linear + stride < count) out[linear + stride] = r.y;
    if (linear + stride * 2u < count) out[linear + stride * 2u] = r.z;
    if (linear + stride * 3u < count) out[linear + stride * 3u] = r.w;
  }
}

}  // namespace detail

inline unsigned philox_grid_x(std::size_t count) {
  if (count == 0) return 0u;
  constexpr std::uint64_t k_block = 256;
  const int sms = device_sm_count();
  const int max_threads = device_attr<cudaDevAttrMaxThreadsPerMultiProcessor>();
  const std::uint64_t blocks_per_sm = static_cast<std::uint64_t>(max_threads >= 256 ? (max_threads / 256) : 4);
  const std::uint64_t max_grid = static_cast<std::uint64_t>(sms > 0 ? sms : 1) * blocks_per_sm;
  const std::uint64_t need_grid = (static_cast<std::uint64_t>(count) + k_block - 1u) / k_block;
  return static_cast<unsigned>(need_grid < max_grid ? need_grid : max_grid);
}

inline void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, std::uint64_t offset,
                               cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(out != nullptr, "fill_normal_philox: null out");
  detail::normal_philox_kernel<256><<<philox_grid_x(count), 256, 0, stream>>>(out, count, seed, offset);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels
