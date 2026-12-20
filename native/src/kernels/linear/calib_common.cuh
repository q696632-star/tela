#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/reduce.cuh"
#include "kernels/common/rng.cuh"
#include "kernels/linear/blas.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace tela::linear::calib {

inline void jacobi_sym_f64(std::vector<double>& a, std::vector<double>& v, std::vector<double>& evals, int q,
                           int max_sweeps = 25) {
  v.assign(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) v[std::size_t(i) * q + i] = 1.0;

  double diag_scale = 0.0;
  for (int i = 0; i < q; ++i) diag_scale = std::max(diag_scale, std::fabs(a[std::size_t(i) * q + i]));
  const double tol = std::max(diag_scale * 1e-13, 1e-30);

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < q - 1; ++p) {
      for (int r = p + 1; r < q; ++r) {
        const double apr = a[std::size_t(p) * q + r];
        const double aabs = std::fabs(apr);
        max_off = std::max(max_off, aabs);
        if (aabs <= tol) continue;

        const double app = a[std::size_t(p) * q + p];
        const double arr = a[std::size_t(r) * q + r];
        const double tau = (arr - app) / (2.0 * apr);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        for (int k = 0; k < q; ++k) {
          if (k == p || k == r) continue;
          const double akp = a[std::size_t(k) * q + p];
          const double akr = a[std::size_t(k) * q + r];
          a[std::size_t(k) * q + p] = a[std::size_t(p) * q + k] = c * akp - s * akr;
          a[std::size_t(k) * q + r] = a[std::size_t(r) * q + k] = s * akp + c * akr;
        }
        a[std::size_t(p) * q + p] = c * c * app - 2.0 * s * c * apr + s * s * arr;
        a[std::size_t(r) * q + r] = s * s * app + 2.0 * s * c * apr + c * c * arr;
        a[std::size_t(p) * q + r] = a[std::size_t(r) * q + p] = 0.0;

        for (int k = 0; k < q; ++k) {
          const double vkp = v[std::size_t(k) * q + p];
          const double vkr = v[std::size_t(k) * q + r];
          v[std::size_t(k) * q + p] = c * vkp - s * vkr;
          v[std::size_t(k) * q + r] = s * vkp + c * vkr;
        }
      }
    }
    if (max_off <= tol) break;
  }
  evals.resize(std::size_t(q));
  for (int i = 0; i < q; ++i) evals[i] = a[std::size_t(i) * q + i];
}

inline bool cholesky_inv_upper_f64(const std::vector<double>& a, std::vector<double>& r_inv, int q,
                                   double rel_cutoff = 1e-12) {
  double max_diag = 0.0;
  for (int i = 0; i < q; ++i) max_diag = std::max(max_diag, a[std::size_t(i) * q + i]);
  const double cutoff = std::max(max_diag * rel_cutoff, 1e-30);
  std::vector<double> r(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) {
    for (int j = i; j < q; ++j) {
      double s = a[std::size_t(i) * q + j];
      for (int p = 0; p < i; ++p) s -= r[std::size_t(p) * q + i] * r[std::size_t(p) * q + j];
      if (i == j) {
        if (!(s > cutoff)) return false;
        r[std::size_t(i) * q + i] = std::sqrt(s);
      } else {
        r[std::size_t(i) * q + j] = s / r[std::size_t(i) * q + i];
      }
    }
  }
  r_inv.assign(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) {
    r_inv[std::size_t(i) * q + i] = 1.0 / r[std::size_t(i) * q + i];
    for (int j = i + 1; j < q; ++j) {
      double s = 0.0;
      for (int p = i; p < j; ++p) s += r_inv[std::size_t(i) * q + p] * r[std::size_t(p) * q + j];
      r_inv[std::size_t(i) * q + j] = -s / r[std::size_t(j) * q + j];
    }
  }
  return true;
}

inline void gram_inv_sqrt_f32(const std::vector<float>& h_gram, std::vector<double>& a_f64, std::vector<double>& v_f64,
                              std::vector<double>& evals, std::vector<float>& h_t, int q, bool try_cholesky,
                              double chol_rel_cutoff = 1e-12, int jacobi_sweeps = 25) {
  a_f64.resize(std::size_t(q) * q);
  h_t.resize(std::size_t(q) * q);
  for (int i = 0; i < q; ++i)
    for (int j = 0; j < q; ++j)
      a_f64[std::size_t(i) * q + j] =
          0.5 * (double(h_gram[std::size_t(i) * q + j]) + double(h_gram[std::size_t(j) * q + i]));

  if (try_cholesky && cholesky_inv_upper_f64(a_f64, v_f64, q, chol_rel_cutoff)) {
    for (std::size_t i = 0; i < std::size_t(q) * q; ++i) h_t[i] = static_cast<float>(v_f64[i]);
    return;
  }
  jacobi_sym_f64(a_f64, v_f64, evals, q, jacobi_sweeps);
  double max_ev = 0.0;
  for (double ev : evals) max_ev = std::max(max_ev, ev);
  const double cutoff = std::max(max_ev * 1e-12, 1e-30);
  for (int i = 0; i < q; ++i) {
    for (int j = 0; j < q; ++j) {
      const double inv = evals[j] > cutoff ? (1.0 / std::sqrt(evals[j])) : 0.0;
      h_t[std::size_t(i) * q + j] = static_cast<float>(v_f64[std::size_t(i) * q + j] * inv);
    }
  }
}

__device__ __forceinline__ double block_sum_256_f64(double val) {
  __shared__ double smem[8];
  return kernels::block_reduce_sum<256>(val, smem);
}

[[maybe_unused]] static __global__ void fill_gaussian_f32_kernel(float* __restrict__ out, std::size_t count,
                                                                 std::uint64_t seed) {
  const std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i0 = pair * 2;
  if (i0 >= count) return;
  const std::uint32_t r0 = kernels::pcg32(seed + pair * 2 + 1);
  const std::uint32_t r1 = kernels::pcg32(seed + pair * 2 + 2);
  const float u1 = fmaxf((float(r0 >> 8) + 0.5f) * 0x1.0p-24f, 1e-7f);
  const float u2 = (float(r1 >> 8) + 0.5f) * 0x1.0p-24f;
  const float rad = sqrtf(-2.f * logf(u1));
  const float ang = 6.283185307179586f * u2;
  out[i0] = rad * cosf(ang);
  if (i0 + 1 < count) out[i0 + 1] = rad * sinf(ang);
}

[[maybe_unused]] static __global__ void col_rms_f32_kernel(const float* __restrict__ w, float* __restrict__ w_rms,
                                                           int n, int k) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  double acc = 0.0;
  for (int r = 0; r < n; ++r) {
    const double v = static_cast<double>(w[std::size_t(r) * k + col]);
    acc += v * v;
  }
  w_rms[col] = fmaxf(static_cast<float>(sqrt(acc / double(n))), 1e-5f);
}

[[maybe_unused]] static __global__ void scale_cols_f32_kernel(float* __restrict__ mat,
                                                              const float* __restrict__ col_scale, int rows, int cols,
                                                              bool invert) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const float s = col_scale[idx % std::size_t(cols)];
  mat[idx] = invert ? (mat[idx] / s) : (mat[idx] * s);
}

template <bool ClampRatio = true>
[[maybe_unused]] static __global__ void factor_norms_f32_kernel(const float* __restrict__ up,
                                                                const float* __restrict__ dn,
                                                                float* __restrict__ alpha_out, int n, int k, int rank) {
  const int r = blockIdx.x;
  if (r >= rank) return;
  double su = 0.0, sd = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const double v = static_cast<double>(up[std::size_t(i) * rank + r]);
    su += v * v;
  }
  for (int c = threadIdx.x; c < k; c += blockDim.x) {
    const double v = static_cast<double>(dn[std::size_t(r) * k + c]);
    sd += v * v;
  }
  __shared__ double sh_u[256], sh_d[256];
  sh_u[threadIdx.x] = su;
  sh_d[threadIdx.x] = sd;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh_u[threadIdx.x] += sh_u[threadIdx.x + s];
      sh_d[threadIdx.x] += sh_d[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double nu = sqrt(sh_u[0]);
    const double nd = sqrt(sh_d[0]);
    float a = 1.0f;
    if (nu > 1e-12 && nd > 1e-12) {
      a = static_cast<float>(sqrt(nd / nu));
      if constexpr (ClampRatio) a = fminf(fmaxf(a, 1e-3f), 1e3f);
    }
    alpha_out[r] = a;
  }
}

[[maybe_unused]] static __global__ void balance_bf16_up_kernel(float* __restrict__ up_f32,
                                                               const float* __restrict__ alpha,
                                                               __nv_bfloat16* __restrict__ up_bf16, int n, int rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(n) * rank) return;
  const float v = alpha ? (up_f32[idx] * alpha[idx % std::size_t(rank)]) : up_f32[idx];
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  up_bf16[idx] = b;
  up_f32[idx] = __bfloat162float(b);
}

[[maybe_unused]] static __global__ void balance_bf16_dn_kernel(float* __restrict__ dn_f32,
                                                               const float* __restrict__ alpha,
                                                               __nv_bfloat16* __restrict__ dn_bf16, int rank, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rank) * k) return;
  const float v = alpha ? (dn_f32[idx] / alpha[idx / std::size_t(k)]) : dn_f32[idx];
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  dn_bf16[idx] = b;
  dn_f32[idx] = __bfloat162float(b);
}

template <bool ClampRatio = true>
inline void balance_bf16_factors(float* up_f32, float* dn_f32, float* rnorm, __nv_bfloat16* up_bf16,
                                 __nv_bfloat16* dn_bf16, int n, int k, int rank, bool balance, cudaStream_t stream) {
  if (balance) factor_norms_f32_kernel<ClampRatio><<<rank, 256, 0, stream>>>(up_f32, dn_f32, rnorm, n, k, rank);
  const float* alpha = balance ? rnorm : nullptr;
  balance_bf16_up_kernel<<<blocks_for(std::size_t(n) * rank, 256), 256, 0, stream>>>(up_f32, alpha, up_bf16, n, rank);
  balance_bf16_dn_kernel<<<blocks_for(std::size_t(rank) * k, 256), 256, 0, stream>>>(dn_f32, alpha, dn_bf16, rank, k);
  CUDA_CHECK(cudaGetLastError());
}

struct SvdBuffers {
  float* d_r = nullptr;
  float* d_y = nullptr;
  float* d_q = nullptr;
  float* d_z = nullptr;
  float* d_b = nullptr;
  float* d_gram = nullptr;
  float* d_u_sc = nullptr;
  float* d_v_sc = nullptr;
  void* d_blas_ws = nullptr;
  std::size_t blas_ws_bytes = 0;
  std::vector<float> h_gram, h_t;
  std::vector<double> a_f64, v_f64, evals;

  void ensure_host(int q) {
    const std::size_t qq = std::size_t(q) * q;
    if (h_gram.size() < qq) h_gram.resize(qq);
    if (h_t.size() < qq) h_t.resize(qq);
    if (a_f64.size() < qq) a_f64.resize(qq);
  }
};

struct SvdOptions {
  bool try_cholesky = true;
  double chol_rel_cutoff = 1e-12;
  int jacobi_sweeps = 20;
  bool extra_reorth = true;
  bool factor_tf32 = false;
  double sv_rel_cutoff = 0.0;
};

inline void orthonormalize_f32(const float* m_in, int rows, int q, float* q_out, SvdBuffers& s,
                               const SvdOptions& opt, cudaStream_t stream) {
  s.ensure_host(q);
  sgemm_rm(true, false, q, q, rows, 1.0f, m_in, q, m_in, q, 0.0f, s.d_gram, q, false, s.d_blas_ws, s.blas_ws_bytes,
           stream);
  CUDA_CHECK(cudaMemcpyAsync(s.h_gram.data(), s.d_gram, std::size_t(q) * q * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);
  gram_inv_sqrt_f32(s.h_gram, s.a_f64, s.v_f64, s.evals, s.h_t, q, opt.try_cholesky, opt.chol_rel_cutoff,
                    opt.jacobi_sweeps);
  CUDA_CHECK(cudaMemcpyAsync(s.d_gram, s.h_t.data(), std::size_t(q) * q * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  sgemm_rm(false, false, rows, q, q, 1.0f, m_in, q, s.d_gram, q, 0.0f, q_out, q, false, s.d_blas_ws, s.blas_ws_bytes,
           stream);
}

template <class MulA, class MulAt, class ProjectB>
inline void randomized_svd_op_f32(int n, int k, int rank, int q, int niter, SvdBuffers& s, const SvdOptions& opt,
                                  float* up_out, float* dn_out, MulA&& mul_a, MulAt&& mul_at, ProjectB&& project_b,
                                  cudaStream_t stream) {
  s.ensure_host(q);
  mul_a(s.d_r, s.d_y);
  orthonormalize_f32(s.d_y, n, q, s.d_q, s, opt, stream);
  for (int it = 0; it < niter; ++it) {
    mul_at(s.d_q, s.d_z);
    orthonormalize_f32(s.d_z, k, q, s.d_r, s, opt, stream);
    mul_a(s.d_r, s.d_y);
    orthonormalize_f32(s.d_y, n, q, s.d_q, s, opt, stream);
  }
  if (opt.extra_reorth) {
    orthonormalize_f32(s.d_q, n, q, s.d_y, s, opt, stream);
    std::swap(s.d_q, s.d_y);
  }
  project_b(s.d_q, s.d_b);

  sgemm_rm(false, true, q, q, k, 1.0f, s.d_b, k, s.d_b, k, 0.0f, s.d_gram, q, false, s.d_blas_ws, s.blas_ws_bytes,
           stream);
  CUDA_CHECK(cudaMemcpyAsync(s.h_gram.data(), s.d_gram, std::size_t(q) * q * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);

  for (int i = 0; i < q; ++i)
    for (int j = 0; j < q; ++j)
      s.a_f64[std::size_t(i) * q + j] =
          0.5 * (double(s.h_gram[std::size_t(i) * q + j]) + double(s.h_gram[std::size_t(j) * q + i]));
  jacobi_sym_f64(s.a_f64, s.v_f64, s.evals, q, opt.jacobi_sweeps);

  std::vector<int> order(static_cast<std::size_t>(q));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int i, int j) { return s.evals[i] > s.evals[j]; });

  const double max_sv = std::sqrt(std::max(s.evals[order[0]], 0.0));
  const double sv_cutoff = opt.sv_rel_cutoff > 0.0 ? std::max(max_sv * opt.sv_rel_cutoff, 1e-12) : 1e-12;
  std::vector<float> h_u_sc(std::size_t(q) * rank), h_v_sc(std::size_t(rank) * q);
  for (int r = 0; r < rank; ++r) {
    const int idx = order[r];
    const double sv = std::sqrt(std::max(s.evals[idx], 0.0));
    const double sq = (opt.sv_rel_cutoff > 0.0 && sv <= sv_cutoff) ? 0.0 : std::sqrt(sv);
    const double inv_sq = sv > sv_cutoff ? (1.0 / sq) : 0.0;
    for (int j = 0; j < q; ++j) {
      h_u_sc[std::size_t(j) * rank + r] = static_cast<float>(s.v_f64[std::size_t(j) * q + idx] * sq);
      h_v_sc[std::size_t(r) * q + j] = static_cast<float>(s.v_f64[std::size_t(j) * q + idx] * inv_sq);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(s.d_u_sc, h_u_sc.data(), h_u_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(s.d_v_sc, h_v_sc.data(), h_v_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  sgemm_rm(false, false, n, rank, q, 1.0f, s.d_q, q, s.d_u_sc, rank, 0.0f, up_out, rank, opt.factor_tf32, s.d_blas_ws,
           s.blas_ws_bytes, stream);
  sgemm_rm(false, false, rank, k, q, 1.0f, s.d_v_sc, q, s.d_b, k, 0.0f, dn_out, k, opt.factor_tf32, s.d_blas_ws,
           s.blas_ws_bytes, stream);
}

inline void randomized_svd_f32(const float* w_nk, int n, int k, int rank, int q, int niter, SvdBuffers& s,
                               const SvdOptions& opt, float* up_out, float* dn_out, cudaStream_t stream) {
  randomized_svd_op_f32(
      n, k, rank, q, niter, s, opt, up_out, dn_out,
      [&](const float* x, float* y) {
        sgemm_rm(false, false, n, q, k, 1.0f, w_nk, k, x, q, 0.0f, y, q, true, s.d_blas_ws, s.blas_ws_bytes, stream);
      },
      [&](const float* q_mat, float* z) {
        sgemm_rm(true, false, k, q, n, 1.0f, w_nk, k, q_mat, q, 0.0f, z, q, true, s.d_blas_ws, s.blas_ws_bytes,
                 stream);
      },
      [&](const float* q_mat, float* b_out) {
        sgemm_rm(true, false, q, k, n, 1.0f, q_mat, q, w_nk, k, 0.0f, b_out, k, false, s.d_blas_ws, s.blas_ws_bytes,
                 stream);
      },
      stream);
}

}
