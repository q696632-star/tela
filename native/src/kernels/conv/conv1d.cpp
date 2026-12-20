#include "kernels/conv/conv1d.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::kernels {

namespace {

constexpr std::uint32_t k_gemm_align_bytes = 16;
constexpr int k_max_transpose_stride = 16;

bool aligned16(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; }

struct TransposePhase {
  int delta;
  int rem;
};

TransposePhase transpose_phase(int tap, int pad, int stride) noexcept {
  const int v = tap - pad;
  int delta = v / stride;
  int rem = v % stride;
  if (rem < 0) {
    rem += stride;
    --delta;
  }
  return {delta, rem};
}

void validate_seq_pair(const Seq1d& x, const float* weight, const Conv1dParams& p, const Seq1d& y, const char* op) {
  TELA_CHECK(x.data != nullptr && weight != nullptr && y.data != nullptr, std::string(op) + ": null tensor pointer");
  TELA_CHECK(x.rows > 0 && y.rows > 0 && x.streams > 0 && x.streams == y.streams, std::string(op) + ": invalid shape");
  TELA_CHECK(x.pad >= 0 && y.pad >= 0, std::string(op) + ": negative pad");
  TELA_CHECK(p.in_ch > 0 && p.out_ch > 0 && p.taps > 0 && p.stride >= 1 && p.dilation >= 1 && p.pad >= 0 &&
                 p.groups >= 1,
             std::string(op) + ": invalid params");
  TELA_CHECK(x.cols == p.in_ch && y.cols == p.out_ch, std::string(op) + ": channel mismatch");
  TELA_CHECK(p.in_ch % p.groups == 0 && p.out_ch % p.groups == 0, std::string(op) + ": channels not divisible by groups");
}

}

void conv1d(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
            void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  validate_seq_pair(x, weight, p, y, "conv1d");

  const int left_need = p.pad;
  const std::int64_t max_row =
      std::int64_t(y.rows - 1) * p.stride + std::int64_t(p.taps - 1) * p.dilation - std::int64_t(p.pad);
  const int right_need = max_row >= x.rows ? int(max_row - x.rows + 1) : 0;

  const bool can_gemm = (p.groups == 1) && ((p.in_ch & 3) == 0) && ((p.out_ch & 3) == 0) && (x.pad >= left_need) &&
                        (x.pad >= right_need) && aligned16(x.at(0)) && aligned16(y.at(0)) && aligned16(weight) &&
                        (!bias || aligned16(bias));
  if (!can_gemm) {
    if (p.groups == 1) perf::state().note("conv1d_fallback", "scalar_non_gemm");
    grouped_conv1d_f32(x, weight, bias, p, y, stream);
    return;
  }

  const cublasComputeType_t compute = p.tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  for (int tap = 0; tap < p.taps; ++tap) {
    linear::DenseGemm g{};
    g.w = weight + std::size_t(tap) * std::size_t(p.out_ch) * std::size_t(p.in_ch);
    g.x = x.at(0) + std::ptrdiff_t(tap * p.dilation - p.pad) * std::ptrdiff_t(x.cols);
    g.y = y.at(0);
    g.bias = tap == 0 ? bias : nullptr;
    g.m = y.rows;
    g.n = p.out_ch;
    g.k = p.in_ch;
    g.compute = compute;
    g.ldx = std::int64_t(p.stride) * x.cols;
    g.stride_x = std::int64_t(x.stride());
    g.ldy = y.cols;
    g.stride_y = std::int64_t(y.stride());
    g.batches = x.streams;
    g.beta = (tap > 0 || p.accumulate) ? 1.f : 0.f;
    g.min_align = k_gemm_align_bytes;
    g.workspace = workspace;
    g.workspace_bytes = workspace_bytes;
    linear::dense_gemm(g, stream);
  }
}

void conv_transpose1d(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
                      void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  validate_seq_pair(x, weight, p, y, "conv_transpose1d");
  TELA_CHECK(p.groups == 1 && p.dilation == 1, "conv_transpose1d: only groups=1 and dilation=1 supported");

  int left_need = 0;
  int right_need = 0;
  for (int tap = 0; tap < p.taps; ++tap) {
    const auto [delta, r] = transpose_phase(tap, p.pad, p.stride);
    if (r >= y.rows) continue;
    const int m_r = div_up(y.rows - r, p.stride);
    if (delta > 0) left_need = std::max(left_need, delta);
    const int max_in = (m_r - 1) - delta;
    if (max_in >= x.rows) right_need = std::max(right_need, max_in - x.rows + 1);
  }

  const bool can_gemm = (p.stride <= k_max_transpose_stride) && (p.taps >= p.stride) && ((p.in_ch & 3) == 0) &&
                        ((p.out_ch & 3) == 0) && (x.pad >= left_need) && (x.pad >= right_need) &&
                        aligned16(x.at(0)) && aligned16(y.at(0)) && aligned16(weight) &&
                        (!bias || aligned16(bias));
  if (!can_gemm) {
    perf::state().note("conv_transpose1d_fallback", "scalar_non_gemm");
    transpose1d_f32(x, weight, bias, p, y, stream);
    return;
  }

  const cublasComputeType_t compute = p.tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  bool phase_seen[k_max_transpose_stride] = {};
  for (int tap = 0; tap < p.taps; ++tap) {
    const auto [delta, r] = transpose_phase(tap, p.pad, p.stride);
    if (r >= y.rows) continue;
    const int m_r = div_up(y.rows - r, p.stride);
    const bool first = !phase_seen[r];
    phase_seen[r] = true;

    linear::DenseGemm g{};
    g.w = weight + std::size_t(tap) * std::size_t(p.out_ch) * std::size_t(p.in_ch);
    g.x = x.at(0) - std::ptrdiff_t(delta) * std::ptrdiff_t(x.cols);
    g.y = y.at(0) + std::ptrdiff_t(r) * std::ptrdiff_t(p.out_ch);
    g.bias = first ? bias : nullptr;
    g.m = m_r;
    g.n = p.out_ch;
    g.k = p.in_ch;
    g.compute = compute;
    g.ldx = x.cols;
    g.stride_x = std::int64_t(x.stride());
    g.ldy = std::int64_t(p.stride) * y.cols;
    g.stride_y = std::int64_t(y.stride());
    g.batches = x.streams;
    g.beta = (first && !p.accumulate) ? 0.f : 1.f;
    g.min_align = k_gemm_align_bytes;
    g.workspace = workspace;
    g.workspace_bytes = workspace_bytes;
    linear::dense_gemm(g, stream);
  }
}

void weight_norm_fold(const float* g, const float* v, int dim0, int dim1, int dim2, int norm_dim, float* out) {
  TELA_CHECK(g != nullptr && v != nullptr && out != nullptr, "weight_norm_fold: null pointer");
  TELA_CHECK(dim0 > 0 && dim1 > 0 && dim2 > 0, "weight_norm_fold: dims must be positive");
  TELA_CHECK(norm_dim >= 0 && norm_dim <= 2, "weight_norm_fold: norm_dim must be in [0, 2]");

  const std::size_t dims[3] = {std::size_t(dim0), std::size_t(dim1), std::size_t(dim2)};
  std::size_t outer = 1;
  for (int d = 0; d < norm_dim; ++d) outer *= dims[d];
  const std::size_t axis = dims[norm_dim];
  std::size_t inner = 1;
  for (int d = norm_dim + 1; d < 3; ++d) inner *= dims[d];
  const std::size_t outer_stride = axis * inner;

  for (std::size_t a = 0; a < axis; ++a) {
    double norm_sq = 0.0;
    for (std::size_t o = 0; o < outer; ++o) {
      const float* src = v + o * outer_stride + a * inner;
      for (std::size_t i = 0; i < inner; ++i) {
        const double val = double(src[i]);
        norm_sq += val * val;
      }
    }
    const double scale = norm_sq > 0.0 ? double(g[a]) / std::sqrt(norm_sq) : 0.0;
    for (std::size_t o = 0; o < outer; ++o) {
      const std::size_t base = o * outer_stride + a * inner;
      for (std::size_t i = 0; i < inner; ++i) out[base + i] = float(double(v[base + i]) * scale);
    }
  }
}

void pack_conv1d_weight(const float* src, float* dst, int out_ch, int in_per_group, int taps, bool transposed) {
  TELA_CHECK(src != nullptr && dst != nullptr, "pack_conv1d_weight: null pointer");
  TELA_CHECK(out_ch > 0 && in_per_group > 0 && taps > 0, "pack_conv1d_weight: dims must be positive");
  const std::size_t oc_n = std::size_t(out_ch);
  const std::size_t ic_n = std::size_t(in_per_group);
  const std::size_t t_n = std::size_t(taps);
  for (std::size_t t = 0; t < t_n; ++t) {
    float* dst_tap = dst + t * oc_n * ic_n;
    for (std::size_t o = 0; o < oc_n; ++o) {
      for (std::size_t i = 0; i < ic_n; ++i) {
        const std::size_t src_off = transposed ? ((i * oc_n + o) * t_n + t) : ((o * ic_n + i) * t_n + t);
        dst_tap[o * ic_n + i] = src[src_off];
      }
    }
  }
}

}
