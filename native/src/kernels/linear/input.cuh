#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>

#include <cstddef>

namespace tela::linear {

__device__ inline float swiglu(float gate, float up) { return gate / (1.f + __expf(-gate)) * up; }

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float k = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

__device__ inline float load_elem(Input input, const __nv_bfloat16* x, int row, int col, int cols) {
  if (input == Input::plain) return __bfloat162float(x[std::size_t(row) * cols + col]);
  if (input == Input::gelu_tanh) return gelu_tanh_f32(__bfloat162float(x[std::size_t(row) * cols + col]));
  const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
  return swiglu(__bfloat162float(r[col]), __bfloat162float(r[cols + col]));
}

__device__ inline void unpack_bf16(uint4 raw, float (&v)[8]) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(pairs[i]);
    v[2 * i] = pair.x, v[2 * i + 1] = pair.y;
  }
}

__device__ __forceinline__ void pack_bf16_8(const float (&v)[8], uint4& raw) {
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
}

__device__ __forceinline__ void load_floats8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ inline void read_input8(Input input, const __nv_bfloat16* x, int row, int col, int cols, float (&v)[8]) {
  if (input == Input::plain) return unpack_bf16(*reinterpret_cast<const uint4*>(x + std::size_t(row) * cols + col), v);
  if (input == Input::gelu_tanh) {
    unpack_bf16(*reinterpret_cast<const uint4*>(x + std::size_t(row) * cols + col), v);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = gelu_tanh_f32(v[k]);
    return;
  }
  const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
  float up[8];
  unpack_bf16(*reinterpret_cast<const uint4*>(r + col), v);
  unpack_bf16(*reinterpret_cast<const uint4*>(r + cols + col), up);
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = swiglu(v[k], up[k]);
}

}
