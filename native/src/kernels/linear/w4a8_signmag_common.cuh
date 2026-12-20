#pragma once

#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::linear::w4a8_signmag {

inline constexpr std::size_t k_ws_align_bytes = 256;

constexpr std::size_t signmag_q_bytes(std::size_t rows, int padded_cols, int q_ranks) noexcept {
  return tela::round_up(static_cast<std::size_t>(q_ranks) * rows * static_cast<std::size_t>(padded_cols),
                      k_ws_align_bytes);
}

constexpr std::size_t signmag_workspace_bytes(std::size_t rows, int cols, int padded_cols, int num_ranks,
                                              bool row_sharded) noexcept {
  if (rows == 0 || cols <= 0) return 0;
  const int pcols = padded_cols > 0 ? padded_cols : tela::round_up(cols, 128);
  const int q_ranks = row_sharded ? (num_ranks > 0 ? num_ranks : 1) : 1;
  const std::size_t q_bytes = signmag_q_bytes(rows, pcols, q_ranks);
  const std::size_t s_bytes =
      tela::round_up(static_cast<std::size_t>(q_ranks) * rows * sizeof(float), k_ws_align_bytes);
  return q_bytes + s_bytes;
}

__device__ __forceinline__ std::uint32_t unpack_signmag_4(std::uint32_t packed4, std::uint32_t scale, bool upper) {
  const std::uint32_t nib = (upper ? (packed4 >> 4) : packed4) & 0x0F0F0F0Fu;
  const std::uint32_t lo = ((nib & 0x00070007u) * scale) & 0x00FF00FFu;
  const std::uint32_t hi = (((nib >> 8) & 0x00070007u) * scale) & 0x00FF00FFu;
  const std::uint32_t mag = lo | (hi << 8);
  const std::uint32_t sbit = (nib >> 3) & 0x01010101u;
  const std::uint32_t inv = mag ^ (sbit * 0xFFu);
  return ((inv & 0x7F7F7F7Fu) + sbit) ^ (inv & 0x80808080u);
}

__device__ __forceinline__ std::int8_t quant_f32_to_i8(float v, float scale) {
  const float qf = fminf(fmaxf(rintf(__fdiv_rn(v, scale)), -127.0f), 127.0f);
  return static_cast<std::int8_t>(static_cast<int>(qf));
}

__device__ __forceinline__ std::uint32_t quant_pack_i8x4(float a, float b, float c, float d, float scale) {
  return static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_to_i8(a, scale))) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_to_i8(b, scale))) << 8) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_to_i8(c, scale))) << 16) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_to_i8(d, scale))) << 24);
}

__device__ __forceinline__ void store_bf16_pair(__nv_bfloat16* dst, int col0, int cols, float v0, float v1,
                                                bool u32_ok) {
  if (col0 + 1 < cols && u32_ok) {
    *reinterpret_cast<std::uint32_t*>(dst) = tela::kernels::pack_bf16x2(v0, v1);
  } else {
    dst[0] = __float2bfloat16_rn(v0);
    if (col0 + 1 < cols) dst[1] = __float2bfloat16_rn(v1);
  }
}

template <bool k_accum>
__device__ __forceinline__ float2 dequant_pair(std::int32_t i0, std::int32_t i1, float rs, float cs0, float cs1,
                                               float& acc0, float& acc1) {
  float v0 = __fmul_rn(__fmul_rn(static_cast<float>(i0), rs), cs0);
  float v1 = __fmul_rn(__fmul_rn(static_cast<float>(i1), rs), cs1);
  if constexpr (k_accum) {
    v0 = __fadd_rn(acc0, v0);
    v1 = __fadd_rn(acc1, v1);
    acc0 = v0;
    acc1 = v1;
  }
  return make_float2(v0, v1);
}

}
