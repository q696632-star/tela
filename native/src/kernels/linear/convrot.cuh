#pragma once

namespace tela::linear {

inline constexpr int k_convrot_group16_smem_stride = 16 * 17;  // 272 floats/half-warp: gcd(17,32)=1 and 272%32=16 -> 0 bank conflicts across warp

// Stride-17 SMEM pad (gcd(17, 32) = 1) eliminates bank conflicts in both 16x16 half-warp ConvRot transposes.
__device__ __forceinline__ void rotate_group16(float (&v)[16], float* sm, int t, unsigned half_mask) {
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3, v[d2 + 4] = s - 2.f * a2, v[d2 + 8] = s - 2.f * a1, v[d2 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3, v[q + 1] = s - 2.f * a2, v[q + 2] = s - 2.f * a1, v[q + 3] = s - 2.f * a0;
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3, v[d0 + 4] = s - 2.f * a2, v[d0 + 8] = s - 2.f * a1, v[d0 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f, v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f, v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

}
