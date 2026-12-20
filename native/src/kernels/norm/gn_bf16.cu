#include "kernels/norm/norm.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::norm {
namespace {

constexpr int k_gn_threads = 256;
constexpr int k_max_gn_tiles = 256;

struct GnPartial {
  double mean;
  double m2;
  std::uint64_t count;
};
static_assert(sizeof(GnPartial) == 24);

int gn_tile_count(int hw) noexcept {
  return std::max(1, std::min(k_max_gn_tiles, (hw + k_gn_threads - 1) / k_gn_threads));
}

__device__ __forceinline__ float silu_fast(float v) {
  return v * __frcp_rn(1.0f + __expf(-v));
}

__device__ __forceinline__ GnPartial gn_from_shifted(float ref, float sum_dx, float sum_dx2, std::uint64_t count) {
  if (count == 0) return {0.0, 0.0, 0};
  const double dn = double(count);
  const double dsum = double(sum_dx);
  const double mean = double(ref) + dsum / dn;
  const double m2 = fmax(0.0, double(sum_dx2) - (dsum * dsum) / dn);
  return {mean, m2, count};
}

__device__ __forceinline__ GnPartial gn_merge(GnPartial a, GnPartial b) {
  if (b.count == 0) return a;
  if (a.count == 0) return b;
  const double na = double(a.count);
  const double nb = double(b.count);
  const double n = na + nb;
  const double delta = b.mean - a.mean;
  return {a.mean + delta * (nb / n), a.m2 + b.m2 + delta * delta * (na * nb / n), a.count + b.count};
}

__device__ __forceinline__ void gn_block_reduce_partial(GnPartial val, GnPartial* smem) {
  const int tid = int(threadIdx.x);
  smem[tid] = val;
  __syncthreads();
#pragma unroll
  for (int stride = k_gn_threads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] = gn_merge(smem[tid], smem[tid + stride]);
    __syncthreads();
  }
}

template <bool SplitTwoGroups>
__global__ void __launch_bounds__(k_gn_threads, 4)
    gn_partial_sums_vec8_kernel(const uint4* __restrict__ x, GnPartial* __restrict__ partials, int frames, int hw,
                                int c_vec8, int groups, int c_per_g_vec8, int tiles) {
  const int tile = int(blockIdx.x);
  const int f = int(blockIdx.y);
  if (f >= frames) return;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);

  const int tid = int(threadIdx.x);
  const int c_v = tid & (c_vec8 - 1);
  const int p_lane = tid / c_vec8;
  const int p_step = k_gn_threads / c_vec8;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4* frame_ptr = x + std::size_t(f) * hw * c_vec8;

  __shared__ GnPartial s_part[k_gn_threads];

  if constexpr (SplitTwoGroups) {
    float ref0 = 0.0f, sum0 = 0.0f, sq0 = 0.0f;
    float ref1 = 0.0f, sum1 = 0.0f, sq1 = 0.0f;
    std::uint32_t rows_seen = 0;
    for (int r = row_begin + p_lane; r < row_end; r += p_step) {
      const uint4 u = l2::ld_stream<l2::Evict::first>(frame_ptr + std::size_t(r) * c_vec8 + c_v, pol);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      if (rows_seen == 0) {
        ref0 = f0.x;
        ref1 = f2.x;
      }
      const float d0 = f0.x - ref0, d1 = f0.y - ref0, d2 = f1.x - ref0, d3 = f1.y - ref0;
      const float d4 = f2.x - ref1, d5 = f2.y - ref1, d6 = f3.x - ref1, d7 = f3.y - ref1;
      sum0 += d0 + d1 + d2 + d3;
      sq0 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq0))));
      sum1 += d4 + d5 + d6 + d7;
      sq1 = fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, fmaf(d7, d7, sq1))));
      ++rows_seen;
    }
    const std::uint64_t cnt = std::uint64_t(rows_seen) * 4;
    s_part[p_lane * c_vec8 + c_v] = gn_from_shifted(ref0, sum0, sq0, cnt);
    __syncthreads();
    if (tid < c_vec8) {
      GnPartial g_part{0.0, 0.0, 0};
      for (int p = 0; p < p_step; ++p) g_part = gn_merge(g_part, s_part[p * c_vec8 + tid]);
      partials[std::size_t(f * groups + tid * 2) * tiles + tile] = g_part;
    }
    __syncthreads();
    s_part[p_lane * c_vec8 + c_v] = gn_from_shifted(ref1, sum1, sq1, cnt);
    __syncthreads();
    if (tid < c_vec8) {
      GnPartial g_part{0.0, 0.0, 0};
      for (int p = 0; p < p_step; ++p) g_part = gn_merge(g_part, s_part[p * c_vec8 + tid]);
      partials[std::size_t(f * groups + tid * 2 + 1) * tiles + tile] = g_part;
    }
  } else {
    float ref = 0.0f, sum = 0.0f, sq = 0.0f;
    std::uint32_t rows_seen = 0;
    for (int r = row_begin + p_lane; r < row_end; r += p_step) {
      const uint4 u = l2::ld_stream<l2::Evict::first>(frame_ptr + std::size_t(r) * c_vec8 + c_v, pol);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      if (rows_seen == 0) ref = f0.x;
      const float d0 = f0.x - ref, d1 = f0.y - ref, d2 = f1.x - ref, d3 = f1.y - ref;
      const float d4 = f2.x - ref, d5 = f2.y - ref, d6 = f3.x - ref, d7 = f3.y - ref;
      sum += d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
      sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq))));
      sq = fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, fmaf(d7, d7, sq))));
      ++rows_seen;
    }
    s_part[p_lane * c_vec8 + c_v] = gn_from_shifted(ref, sum, sq, std::uint64_t(rows_seen) * 8);
    __syncthreads();
    if (tid < groups) {
      const int c_start = tid * c_per_g_vec8;
      GnPartial g_part{0.0, 0.0, 0};
      for (int p = 0; p < p_step; ++p) {
        const int row_off = p * c_vec8 + c_start;
        for (int k = 0; k < c_per_g_vec8; ++k) g_part = gn_merge(g_part, s_part[row_off + k]);
      }
      partials[std::size_t(f * groups + tid) * tiles + tile] = g_part;
    }
  }
}

__global__ void gn_partial_sums_kernel(const __nv_bfloat16* __restrict__ x, GnPartial* __restrict__ partials,
                                       int frames, int hw, int channels, int groups, int c_per_g, int tiles) {
  const int tile = int(blockIdx.x);
  const int fg = int(blockIdx.y);
  const int f = fg / groups;
  const int group = fg - f * groups;
  if (f >= frames) return;
  const int c0 = group * c_per_g;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);
  const __nv_bfloat16* frame_ptr = x + std::size_t(f) * hw * channels;

  float ref = 0.0f;
  float sum = 0.0f;
  float sum_sq = 0.0f;
  std::uint64_t count = 0;
  for (int r = row_begin + int(threadIdx.x); r < row_end; r += k_gn_threads) {
    const __nv_bfloat16* row_ptr = frame_ptr + std::size_t(r) * channels + c0;
    for (int i = 0; i < c_per_g; ++i) {
      const float v = to_f32(row_ptr[i]);
      if (count == 0) ref = v;
      const float dx = v - ref;
      sum += dx;
      sum_sq = fmaf(dx, dx, sum_sq);
      ++count;
    }
  }

  __shared__ GnPartial s_part[k_gn_threads];
  gn_block_reduce_partial(gn_from_shifted(ref, sum, sum_sq, count), s_part);
  if (threadIdx.x == 0) partials[std::size_t(fg) * tiles + tile] = s_part[0];
}

__global__ void gn_finalize_stats_kernel(const GnPartial* __restrict__ partials, float2* __restrict__ stats, int tiles,
                                         float eps) {
  const int fg = int(blockIdx.x);
  const GnPartial* src = partials + std::size_t(fg) * tiles;
  GnPartial acc{0.0, 0.0, 0};
  for (int t = int(threadIdx.x); t < tiles; t += k_gn_threads) acc = gn_merge(acc, src[t]);
  __shared__ GnPartial s_part[k_gn_threads];
  gn_block_reduce_partial(acc, s_part);
  if (threadIdx.x == 0) {
    const double mean = s_part[0].mean;
    const double var = (s_part[0].count > 0) ? fmax(s_part[0].m2 / double(s_part[0].count), 0.0) : 0.0;
    stats[fg] = {float(mean), float(1.0 / sqrt(var + double(eps)))};
  }
}

template <bool ApplySilu, bool SplitTwoGroups>
__global__ void __launch_bounds__(k_gn_threads, 4)
    gn_apply_vec8_kernel(const uint4* x, const float2* __restrict__ stats,
                         const float* __restrict__ weight, const float* __restrict__ bias, uint4* out,
                         int frames, int hw, int c_vec8, int groups, int c_per_g_vec8, int tiles) {
  const int tile = int(blockIdx.x);
  const int f = int(blockIdx.y);
  if (f >= frames) return;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);

  const int tid = int(threadIdx.x);
  const int c_v = tid & (c_vec8 - 1);
  const int p_lane = tid / c_vec8;
  const int p_step = k_gn_threads / c_vec8;
  const int c0 = c_v << 3;

  float4 w0 = {1.0f, 1.0f, 1.0f, 1.0f};
  float4 w1 = {1.0f, 1.0f, 1.0f, 1.0f};
  float4 b0 = {0.0f, 0.0f, 0.0f, 0.0f};
  float4 b1 = {0.0f, 0.0f, 0.0f, 0.0f};
  if (weight != nullptr) {
    w0 = *reinterpret_cast<const float4*>(weight + c0);
    w1 = *reinterpret_cast<const float4*>(weight + c0 + 4);
  }
  if (bias != nullptr) {
    b0 = *reinterpret_cast<const float4*>(bias + c0);
    b1 = *reinterpret_cast<const float4*>(bias + c0 + 4);
  }

  float2 st0, st1;
  if constexpr (SplitTwoGroups) {
    st0 = __ldg(&stats[f * groups + c_v * 2]);
    st1 = __ldg(&stats[f * groups + c_v * 2 + 1]);
  } else {
    st0 = __ldg(&stats[f * groups + c_v / c_per_g_vec8]);
    st1 = st0;
  }

  const float a0 = st0.y * w0.x, d0 = fmaf(-st0.x, a0, b0.x);
  const float a1 = st0.y * w0.y, d1 = fmaf(-st0.x, a1, b0.y);
  const float a2 = st0.y * w0.z, d2 = fmaf(-st0.x, a2, b0.z);
  const float a3 = st0.y * w0.w, d3 = fmaf(-st0.x, a3, b0.w);
  const float a4 = st1.y * w1.x, d4 = fmaf(-st1.x, a4, b1.x);
  const float a5 = st1.y * w1.y, d5 = fmaf(-st1.x, a5, b1.y);
  const float a6 = st1.y * w1.z, d6 = fmaf(-st1.x, a6, b1.z);
  const float a7 = st1.y * w1.w, d7 = fmaf(-st1.x, a7, b1.w);

  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t frame_off = std::size_t(f) * hw * c_vec8;
  const uint4* src_frame = x + frame_off;
  uint4* dst_frame = out + frame_off;

  for (int r = row_begin + p_lane; r < row_end; r += p_step) {
    const std::size_t off = std::size_t(r) * c_vec8 + c_v;
    const uint4 u = l2::ld_stream<l2::Evict::first>(src_frame + off, pol);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));

    float v0 = fmaf(f0.x, a0, d0);
    float v1 = fmaf(f0.y, a1, d1);
    float v2 = fmaf(f1.x, a2, d2);
    float v3 = fmaf(f1.y, a3, d3);
    float v4 = fmaf(f2.x, a4, d4);
    float v5 = fmaf(f2.y, a5, d5);
    float v6 = fmaf(f3.x, a6, d6);
    float v7 = fmaf(f3.y, a7, d7);
    if constexpr (ApplySilu) {
      v0 = silu_fast(v0);
      v1 = silu_fast(v1);
      v2 = silu_fast(v2);
      v3 = silu_fast(v3);
      v4 = silu_fast(v4);
      v5 = silu_fast(v5);
      v6 = silu_fast(v6);
      v7 = silu_fast(v7);
    }
    uint4 res;
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(v4, v5);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(v6, v7);
    res.x = *reinterpret_cast<const std::uint32_t*>(&o0);
    res.y = *reinterpret_cast<const std::uint32_t*>(&o1);
    res.z = *reinterpret_cast<const std::uint32_t*>(&o2);
    res.w = *reinterpret_cast<const std::uint32_t*>(&o3);
    l2::st16<l2::Evict::first>(dst_frame + off, res, pol);
  }
}

template <bool ApplySilu>
__global__ void gn_apply_scalar_kernel(const __nv_bfloat16* x, const float2* __restrict__ stats,
                                       const float* __restrict__ weight, const float* __restrict__ bias,
                                       __nv_bfloat16* out, std::size_t total, int hw, int channels,
                                       int groups, int c_per_g) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t row = idx / std::size_t(channels);
  const int c = int(idx - row * std::size_t(channels));
  const int f = int(row / std::size_t(hw));
  const int g = c / c_per_g;
  const float2 st = __ldg(&stats[f * groups + g]);
  float v = (to_f32(x[idx]) - st.x) * st.y;
  if (weight != nullptr) v *= __ldg(&weight[c]);
  if (bias != nullptr) v += __ldg(&bias[c]);
  if constexpr (ApplySilu) v = silu_fast(v);
  out[idx] = from_f32<__nv_bfloat16>(v);
}

struct GnFastFlags {
  int c_vec8 = 0;
  bool split2 = false;
  bool whole = false;
};

GnFastFlags classify_vec8(const __nv_bfloat16* x, int channels, int groups) noexcept {
  const int c_per_g = channels / groups;
  const int c_vec8 = channels >> 3;
  const bool pow2_vec8 = ((channels & 7) == 0) && c_vec8 > 0 && c_vec8 <= k_gn_threads &&
                         ((c_vec8 & (c_vec8 - 1)) == 0);
  const bool aligned_x = kernels::is_aligned16(x);
  return {c_vec8, pow2_vec8 && (c_per_g == 4) && aligned_x,
          pow2_vec8 && ((c_per_g & 7) == 0) && (groups <= k_gn_threads) && aligned_x};
}

}

std::size_t group_norm_stats_workspace_bytes(int frames, int hw, int groups) noexcept {
  if (frames <= 0 || hw <= 0 || groups <= 0) return 0;
  const int tiles = gn_tile_count(hw);
  const std::size_t fg = std::size_t(frames) * groups;
  return round_up(fg * std::size_t(tiles) * sizeof(GnPartial), 256);
}

std::size_t group_norm_workspace_bytes(int frames, int hw, int groups) noexcept {
  if (frames <= 0 || hw <= 0 || groups <= 0) return 0;
  const std::size_t fg = std::size_t(frames) * groups;
  return group_norm_stats_workspace_bytes(frames, hw, groups) + round_up(fg * sizeof(float2), 256);
}

void group_norm_stats_bf16(const __nv_bfloat16* x, float2* stats_out, void* workspace, int frames, int hw,
                           int channels, int groups, float eps, cudaStream_t stream) {
  TELA_CHECK(x != nullptr && stats_out != nullptr && workspace != nullptr, "norm::group_norm_stats_bf16: null pointer");
  TELA_CHECK(frames > 0 && hw > 0 && channels > 0 && groups > 0 && (channels % groups) == 0,
           "norm::group_norm_stats_bf16: invalid dimensions");
  TELA_CHECK(eps > 0.0f && std::isfinite(eps), "norm::group_norm_stats_bf16: eps must be finite and > 0");
  const std::int64_t fg64 = std::int64_t(frames) * groups;
  TELA_CHECK(fg64 <= 65535, "norm::group_norm_stats_bf16: frames * groups exceeds grid.y limit");
  const int fg = int(fg64);
  const int c_per_g = channels / groups;
  const int tiles = gn_tile_count(hw);

  const std::size_t x_bytes = std::size_t(frames) * hw * channels * sizeof(__nv_bfloat16);
  const std::size_t stats_bytes = std::size_t(fg) * sizeof(float2);
  const std::size_t ws_bytes = group_norm_stats_workspace_bytes(frames, hw, groups);
  TELA_CHECK(!overlaps(x, x_bytes, stats_out, stats_bytes), "norm::group_norm_stats_bf16: stats_out overlaps x");
  TELA_CHECK(!overlaps(x, x_bytes, workspace, ws_bytes), "norm::group_norm_stats_bf16: workspace overlaps x");
  TELA_CHECK(!overlaps(stats_out, stats_bytes, workspace, ws_bytes),
           "norm::group_norm_stats_bf16: stats_out overlaps workspace");

  auto* partials = static_cast<GnPartial*>(workspace);
  const GnFastFlags fast = classify_vec8(x, channels, groups);
  if (fast.split2 || fast.whole) {
    const dim3 p_grid(static_cast<unsigned>(tiles), static_cast<unsigned>(frames));
    if (fast.split2) {
      gn_partial_sums_vec8_kernel<true><<<p_grid, k_gn_threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), partials, frames, hw, fast.c_vec8, groups, 0, tiles);
    } else {
      gn_partial_sums_vec8_kernel<false><<<p_grid, k_gn_threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), partials, frames, hw, fast.c_vec8, groups, c_per_g >> 3, tiles);
    }
  } else {
    const dim3 p_grid(static_cast<unsigned>(tiles), static_cast<unsigned>(fg));
    gn_partial_sums_kernel<<<p_grid, k_gn_threads, 0, stream>>>(x, partials, frames, hw, channels, groups, c_per_g,
                                                                tiles);
  }
  CUDA_CHECK(cudaGetLastError());

  gn_finalize_stats_kernel<<<static_cast<unsigned>(fg), k_gn_threads, 0, stream>>>(partials, stats_out, tiles, eps);
  CUDA_CHECK(cudaGetLastError());
}

void group_norm_apply_bf16(const __nv_bfloat16* x, const float2* stats, const float* weight, const float* bias,
                           __nv_bfloat16* out, int frames, int hw, int channels, int groups, bool silu,
                           cudaStream_t stream) {
  TELA_CHECK(x != nullptr && stats != nullptr && out != nullptr, "norm::group_norm_apply_bf16: null pointer");
  TELA_CHECK(frames > 0 && hw > 0 && channels > 0 && groups > 0 && (channels % groups) == 0,
           "norm::group_norm_apply_bf16: invalid dimensions");
  const std::int64_t fg64 = std::int64_t(frames) * groups;
  TELA_CHECK(fg64 <= 65535, "norm::group_norm_apply_bf16: frames * groups exceeds grid.y limit");

  const std::size_t buf_bytes = std::size_t(frames) * hw * channels * sizeof(__nv_bfloat16);
  const std::size_t stats_bytes = std::size_t(fg64) * sizeof(float2);
  TELA_CHECK(x == out || !overlaps(x, buf_bytes, out, buf_bytes),
           "norm::group_norm_apply_bf16: out partially overlaps x");
  TELA_CHECK(!overlaps(out, buf_bytes, stats, stats_bytes), "norm::group_norm_apply_bf16: out overlaps stats");
  if (weight != nullptr) {
    TELA_CHECK(!overlaps(out, buf_bytes, weight, std::size_t(channels) * sizeof(float)),
             "norm::group_norm_apply_bf16: out overlaps weight");
  }
  if (bias != nullptr) {
    TELA_CHECK(!overlaps(out, buf_bytes, bias, std::size_t(channels) * sizeof(float)),
             "norm::group_norm_apply_bf16: out overlaps bias");
  }

  const int c_per_g = channels / groups;
  const GnFastFlags fast = classify_vec8(x, channels, groups);
  const bool fast_apply = (fast.split2 || fast.whole) && kernels::is_aligned16(out) &&
                          (weight == nullptr || kernels::is_aligned16(weight)) &&
                          (bias == nullptr || kernels::is_aligned16(bias));
  if (fast_apply) {
    const int apply_tiles = std::max(1, std::min(1024, (hw + (k_gn_threads / fast.c_vec8) * 4 - 1) /
                                                           ((k_gn_threads / fast.c_vec8) * 4)));
    const dim3 a_grid(static_cast<unsigned>(apply_tiles), static_cast<unsigned>(frames));
    const int c_pg_v8 = fast.split2 ? 0 : (c_per_g >> 3);
    if (silu) {
      if (fast.split2) {
        gn_apply_vec8_kernel<true, true><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw,
            fast.c_vec8, groups, 0, apply_tiles);
      } else {
        gn_apply_vec8_kernel<true, false><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw,
            fast.c_vec8, groups, c_pg_v8, apply_tiles);
      }
    } else {
      if (fast.split2) {
        gn_apply_vec8_kernel<false, true><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw,
            fast.c_vec8, groups, 0, apply_tiles);
      } else {
        gn_apply_vec8_kernel<false, false><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw,
            fast.c_vec8, groups, c_pg_v8, apply_tiles);
      }
    }
  } else {
    const std::size_t total = std::size_t(frames) * hw * channels;
    const unsigned grid = blocks_for(total, k_gn_threads);
    if (silu) {
      gn_apply_scalar_kernel<true><<<grid, k_gn_threads, 0, stream>>>(x, stats, weight, bias, out, total, hw, channels,
                                                                      groups, c_per_g);
    } else {
      gn_apply_scalar_kernel<false><<<grid, k_gn_threads, 0, stream>>>(x, stats, weight, bias, out, total, hw, channels,
                                                                       groups, c_per_g);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void group_norm_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out,
                     void* workspace, int frames, int hw, int channels, int groups, float eps, bool silu,
                     cudaStream_t stream) {
  TELA_CHECK(workspace != nullptr, "norm::group_norm_bf16: null workspace");
  const std::size_t partial_bytes = group_norm_stats_workspace_bytes(frames, hw, groups);
  auto* stats = reinterpret_cast<float2*>(static_cast<std::byte*>(workspace) + partial_bytes);
  group_norm_stats_bf16(x, stats, workspace, frames, hw, channels, groups, eps, stream);
  group_norm_apply_bf16(x, stats, weight, bias, out, frames, hw, channels, groups, silu, stream);
}

}
