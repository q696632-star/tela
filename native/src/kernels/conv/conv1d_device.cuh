#pragma once

#include "kernels/conv/conv1d.h"

#include <cuda_runtime.h>

namespace tela::kernels {

__device__ __forceinline__ float* seq1d_at(const Seq1d& q, int stream, int row = 0) noexcept {
  return q.data + (std::ptrdiff_t(q.pad) + std::ptrdiff_t(stream) * std::ptrdiff_t(q.rows + q.pad) +
                   std::ptrdiff_t(row)) *
                      std::ptrdiff_t(q.cols);
}

__device__ __forceinline__ float sin_sq_fast(float x) {
  constexpr float k_inv_pi = 0.31830988618379067154f;
  constexpr float k_pi_hi = 3.1416015625f;
  constexpr float k_pi_lo = -8.908910206761537e-6f;
  const float k = rintf(x * k_inv_pi);
  const float r = fmaf(-k, k_pi_lo, fmaf(-k, k_pi_hi, x));
  const float r2 = r * r;
  float p = fmaf(r2, 2.601903036e-6f, -1.980741872e-4f);
  p = fmaf(r2, p, 8.333025139e-3f);
  p = fmaf(r2, p, -1.666665668e-1f);
  const float sn = fmaf(r * r2, p, r);
  return sn * sn;
}

}  // namespace tela::kernels
