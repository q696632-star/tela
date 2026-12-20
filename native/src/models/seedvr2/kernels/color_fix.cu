#include "models/seedvr2/kernels/color_fix.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::models::seedvr2::color_fix {
namespace {

constexpr int k_threads = 256;
constexpr int k_wavelet_levels = 5;
constexpr float k_lab_delta = 6.0f / 29.0f;
constexpr float k_lab_delta3 = k_lab_delta * k_lab_delta * k_lab_delta;
constexpr float k_lab_kappa = (29.0f / 3.0f) * (29.0f / 3.0f) * (29.0f / 3.0f);
constexpr float k_d65_x = 0.95047f;
constexpr float k_d65_z = 1.08883f;
constexpr float k_lab_lum_weight = 0.8f;

__global__ void blur_h_kernel(const float* __restrict__ src, float* __restrict__ dst, int h, int w, int radius) {
  const std::size_t total = std::size_t(h) * w * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % 3);
  const std::size_t px = idx / 3;
  const int y = int(px / w);
  const int x = int(px - std::size_t(y) * w);
  const int xl = max(0, x - radius);
  const int xr = min(w - 1, x + radius);
  const float* row = src + std::size_t(y) * w * 3;
  dst[idx] = 0.25f * row[xl * 3 + c] + 0.5f * row[x * 3 + c] + 0.25f * row[xr * 3 + c];
}

__global__ void blur_v_kernel(const float* __restrict__ src, float* __restrict__ dst, int h, int w, int radius) {
  const std::size_t total = std::size_t(h) * w * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % 3);
  const std::size_t px = idx / 3;
  const int y = int(px / w);
  const int x = int(px - std::size_t(y) * w);
  const int yt = max(0, y - radius);
  const int yb = min(h - 1, y + radius);
  const std::size_t stride = std::size_t(w) * 3;
  dst[idx] = 0.25f * src[yt * stride + x * 3 + c] + 0.5f * src[y * stride + x * 3 + c] +
             0.25f * src[yb * stride + x * 3 + c];
}

__global__ void wavelet_reconstruct_kernel(const float* __restrict__ content, const float* __restrict__ content_low,
                                           const float* __restrict__ style_low, float* __restrict__ out,
                                           std::size_t total) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) out[i] = fminf(fmaxf((content[i] - content_low[i]) + style_low[i], -1.0f), 1.0f);
}

__device__ __forceinline__ float srgb_to_lin(float v) {
  return (v > 0.04045f) ? powf((v + 0.055f) / 1.055f, 2.4f) : (v / 12.92f);
}

__device__ __forceinline__ float lin_to_srgb(float v) {
  return (v > 0.0031308f) ? (powf(fmaxf(v, 0.0f), 1.0f / 2.4f) * 1.055f - 0.055f) : (v * 12.92f);
}

__device__ __forceinline__ float xyz_to_f(float v) {
  return (v > k_lab_delta3) ? cbrtf(v) : ((v * k_lab_kappa + 16.0f) / 116.0f);
}

__device__ __forceinline__ float f_to_xyz(float f) {
  return (f > k_lab_delta) ? (f * f * f) : ((f * 116.0f - 16.0f) / k_lab_kappa);
}

__global__ void rgb_to_lab_planar_kernel(const float* __restrict__ rgb_hwc, float* __restrict__ lab_l,
                                         float* __restrict__ lab_a, float* __restrict__ lab_b, int n_px) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_px) return;
  const float r = srgb_to_lin(fminf(fmaxf((rgb_hwc[i * 3 + 0] + 1.0f) * 0.5f, 0.0f), 1.0f));
  const float g = srgb_to_lin(fminf(fmaxf((rgb_hwc[i * 3 + 1] + 1.0f) * 0.5f, 0.0f), 1.0f));
  const float b = srgb_to_lin(fminf(fmaxf((rgb_hwc[i * 3 + 2] + 1.0f) * 0.5f, 0.0f), 1.0f));

  const float x = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / k_d65_x;
  const float y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
  const float z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / k_d65_z;

  const float fx = xyz_to_f(x);
  const float fy = xyz_to_f(y);
  const float fz = xyz_to_f(z);
  lab_l[i] = fy * 116.0f - 16.0f;
  lab_a[i] = (fx - fy) * 500.0f;
  lab_b[i] = (fy - fz) * 200.0f;
}

__global__ void lab_planar_to_rgb_kernel(const float* __restrict__ lab_l, const float* __restrict__ lab_a,
                                         const float* __restrict__ lab_b, float* __restrict__ rgb_hwc, int n_px) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_px) return;
  const float L = lab_l[i];
  const float a = lab_a[i];
  const float b = lab_b[i];

  const float fy = (L + 16.0f) / 116.0f;
  const float fx = a / 500.0f + fy;
  const float fz = fy - b / 200.0f;

  const float x = f_to_xyz(fx) * k_d65_x;
  const float y = f_to_xyz(fy);
  const float z = f_to_xyz(fz) * k_d65_z;

  const float rl = 3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
  const float gl = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
  const float bl = 0.0556434f * x - 0.2040259f * y + 1.0572252f * z;

  const float r = fminf(fmaxf(lin_to_srgb(rl), 0.0f), 1.0f);
  const float g = fminf(fmaxf(lin_to_srgb(gl), 0.0f), 1.0f);
  const float bv = fminf(fmaxf(lin_to_srgb(bl), 0.0f), 1.0f);

  rgb_hwc[i * 3 + 0] = r * 2.0f - 1.0f;
  rgb_hwc[i * 3 + 1] = g * 2.0f - 1.0f;
  rgb_hwc[i * 3 + 2] = bv * 2.0f - 1.0f;
}

__global__ void iota_i32_kernel(std::int32_t* __restrict__ idx, int n) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) idx[i] = i;
}

__global__ void scatter_matched_kernel(const std::int32_t* __restrict__ src_idx, const float* __restrict__ ref_sorted,
                                       float* __restrict__ dst, float blend_orig, int n) {
  const int r = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= n) return;
  const int dst_pos = src_idx[r];
  if (blend_orig > 0.0f) dst[dst_pos] = dst[dst_pos] * blend_orig + ref_sorted[r] * (1.0f - blend_orig);
  else dst[dst_pos] = ref_sorted[r];
}

__global__ void adain_stats_partials_kernel(const float* __restrict__ img_hwc, float2* __restrict__ partials, int n_px,
                                            int tiles) {
  const int tile = int(blockIdx.x);
  const int c = int(blockIdx.y);
  const int chunk = (n_px + tiles - 1) / tiles;
  const int begin = tile * chunk;
  const int end = min(n_px, begin + chunk);
  float sum = 0.0f, sq = 0.0f;
  for (int i = begin + int(threadIdx.x); i < end; i += k_threads) {
    const float v = img_hwc[std::size_t(i) * 3 + c];
    sum += v;
    sq += v * v;
  }
  __shared__ float s1[k_threads / 32], s2[k_threads / 32];
  sum = kernels::block_reduce_sum<k_threads>(sum, s1);
  sq = kernels::block_reduce_sum<k_threads>(sq, s2);
  if (threadIdx.x == 0) partials[c * tiles + tile] = {sum, sq};
}

__global__ void adain_finalize_kernel(const float2* __restrict__ p_c, const float2* __restrict__ p_s,
                                      float4* __restrict__ params, int n_px, int tiles) {
  const int c = int(blockIdx.x);
  float sc = 0.0f, sqc = 0.0f, ss = 0.0f, sqs = 0.0f;
  for (int t = int(threadIdx.x); t < tiles; t += k_threads) {
    const float2 a = p_c[c * tiles + t];
    const float2 b = p_s[c * tiles + t];
    sc += a.x;
    sqc += a.y;
    ss += b.x;
    sqs += b.y;
  }
  __shared__ float s1[k_threads / 32], s2[k_threads / 32], s3[k_threads / 32], s4[k_threads / 32];
  sc = kernels::block_reduce_sum<k_threads>(sc, s1);
  sqc = kernels::block_reduce_sum<k_threads>(sqc, s2);
  ss = kernels::block_reduce_sum<k_threads>(ss, s3);
  sqs = kernels::block_reduce_sum<k_threads>(sqs, s4);
  if (threadIdx.x == 0) {
    const float inv = 1.0f / float(n_px);
    const float mc = sc * inv;
    const float vc = fmaxf(sqc * inv - mc * mc, 0.0f);
    const float ms = ss * inv;
    const float vs = fmaxf(sqs * inv - ms * ms, 0.0f);
    params[c] = {mc, rsqrtf(vc + 1e-5f), ms, sqrtf(vs + 1e-5f)};
  }
}

__global__ void adain_apply_kernel(const float* __restrict__ content, const float4* __restrict__ params,
                                   float* __restrict__ out, std::size_t total) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float4 p = params[i % 3];
  const float v = (content[i] - p.x) * p.y * p.w + p.z;
  out[i] = fminf(fmaxf(v, -1.0f), 1.0f);
}

void run_lowpass_5(const float* src, float* cur, float* tmp, int h, int w, cudaStream_t stream) {
  const int max_safe = std::max(1, std::min(h, w) / 8);
  const std::size_t total = std::size_t(h) * w * 3;
  const unsigned grid = blocks_for(total, k_threads);
  const float* in = src;
  for (int i = 0; i < k_wavelet_levels; ++i) {
    const int radius = std::min(1 << i, max_safe);
    blur_h_kernel<<<grid, k_threads, 0, stream>>>(in, tmp, h, w, radius);
    CUDA_CHECK(cudaGetLastError());
    blur_v_kernel<<<grid, k_threads, 0, stream>>>(tmp, cur, h, w, radius);
    CUDA_CHECK(cudaGetLastError());
    in = cur;
  }
}

std::size_t cub_sort_temp_bytes(int n_px) {
  std::size_t b_pairs = 0, b_keys = 0;
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b_pairs, static_cast<const float*>(nullptr),
                                             static_cast<float*>(nullptr), static_cast<const std::int32_t*>(nullptr),
                                             static_cast<std::int32_t*>(nullptr), n_px));
  CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b_keys, static_cast<const float*>(nullptr),
                                            static_cast<float*>(nullptr), n_px));
  return std::max(b_pairs, b_keys);
}

int adain_tiles(int n_px) noexcept { return std::max(1, std::min(256, (n_px + k_threads - 1) / k_threads)); }

}

std::size_t workspace_bytes(int h, int w, ColorFixKind kind) {
  if (kind == ColorFixKind::off || h <= 0 || w <= 0) return 0;
  const std::size_t n_px = std::size_t(h) * w;
  const std::size_t img_bytes = round_up(n_px * 3 * sizeof(float), 256);
  if (kind == ColorFixKind::wavelet) return 3 * img_bytes;
  if (kind == ColorFixKind::adain) {
    const int tiles = adain_tiles(static_cast<int>(n_px));
    return 2 * round_up(std::size_t(3) * tiles * sizeof(float2), 256) + round_up(3 * sizeof(float4), 256);
  }
  const std::size_t ch_bytes = round_up(n_px * sizeof(float), 256);
  const std::size_t idx_bytes = round_up(n_px * sizeof(std::int32_t), 256);
  const std::size_t cub_bytes = round_up(cub_sort_temp_bytes(static_cast<int>(n_px)), 256);
  return 3 * img_bytes + 8 * ch_bytes + 2 * idx_bytes + cub_bytes;
}

void apply(const float* content_hwc, const float* style_hwc, float* out_hwc, void* workspace,
           std::size_t workspace_size_bytes, int h, int w, ColorFixKind kind, cudaStream_t stream) {
  TELA_CHECK(content_hwc && style_hwc && out_hwc && h > 0 && w > 0, "seedvr2::color_fix::apply: invalid args");
  const std::size_t n_px = std::size_t(h) * w;
  const std::size_t total = n_px * 3;
  if (kind == ColorFixKind::off) {
    if (out_hwc != content_hwc)
      CUDA_CHECK(cudaMemcpyAsync(out_hwc, content_hwc, total * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  TELA_CHECK(workspace && workspace_size_bytes >= workspace_bytes(h, w, kind),
           "seedvr2::color_fix::apply: workspace too small");
  Bump bump = Bump::over(workspace, workspace_size_bytes);

  if (kind == ColorFixKind::adain) {
    const int tiles = adain_tiles(static_cast<int>(n_px));
    auto* p_c = bump.alloc<float2>(std::size_t(3) * tiles);
    auto* p_s = bump.alloc<float2>(std::size_t(3) * tiles);
    auto* params = bump.alloc<float4>(3);
    const dim3 g(static_cast<unsigned>(tiles), 3u);
    adain_stats_partials_kernel<<<g, k_threads, 0, stream>>>(content_hwc, p_c, static_cast<int>(n_px), tiles);
    CUDA_CHECK(cudaGetLastError());
    adain_stats_partials_kernel<<<g, k_threads, 0, stream>>>(style_hwc, p_s, static_cast<int>(n_px), tiles);
    CUDA_CHECK(cudaGetLastError());
    adain_finalize_kernel<<<3u, k_threads, 0, stream>>>(p_c, p_s, params, static_cast<int>(n_px), tiles);
    CUDA_CHECK(cudaGetLastError());
    adain_apply_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(content_hwc, params, out_hwc, total);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  auto* content_low = bump.alloc<float>(total);
  auto* style_low = bump.alloc<float>(total);
  auto* blur_tmp = bump.alloc<float>(total);
  run_lowpass_5(content_hwc, content_low, blur_tmp, h, w, stream);
  run_lowpass_5(style_hwc, style_low, blur_tmp, h, w, stream);
  wavelet_reconstruct_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      content_hwc, content_low, style_low, out_hwc, total);
  CUDA_CHECK(cudaGetLastError());

  if (kind == ColorFixKind::wavelet) return;

  auto* c_l = bump.alloc<float>(n_px);
  auto* c_a = bump.alloc<float>(n_px);
  auto* c_b = bump.alloc<float>(n_px);
  auto* s_l = bump.alloc<float>(n_px);
  auto* s_a = bump.alloc<float>(n_px);
  auto* s_b = bump.alloc<float>(n_px);
  auto* keys_sorted = bump.alloc<float>(n_px);
  auto* ref_sorted = bump.alloc<float>(n_px);
  auto* idx_in = bump.alloc<std::int32_t>(n_px);
  auto* idx_sorted = bump.alloc<std::int32_t>(n_px);
  std::size_t cub_bytes = cub_sort_temp_bytes(static_cast<int>(n_px));
  void* cub_tmp = bump.alloc<std::byte>(std::max<std::size_t>(cub_bytes, 16));

  const unsigned px_grid = blocks_for(n_px, k_threads);
  rgb_to_lab_planar_kernel<<<px_grid, k_threads, 0, stream>>>(out_hwc, c_l, c_a, c_b, static_cast<int>(n_px));
  CUDA_CHECK(cudaGetLastError());
  rgb_to_lab_planar_kernel<<<px_grid, k_threads, 0, stream>>>(style_hwc, s_l, s_a, s_b, static_cast<int>(n_px));
  CUDA_CHECK(cudaGetLastError());
  iota_i32_kernel<<<px_grid, k_threads, 0, stream>>>(idx_in, static_cast<int>(n_px));
  CUDA_CHECK(cudaGetLastError());

  auto match_channel = [&](float* c_ch, const float* s_ch, float blend_orig) {
    std::size_t tmp_b = cub_bytes;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(cub_tmp, tmp_b, c_ch, keys_sorted, idx_in, idx_sorted,
                                               static_cast<int>(n_px), 0, 32, stream));
    tmp_b = cub_bytes;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(cub_tmp, tmp_b, s_ch, ref_sorted, static_cast<int>(n_px), 0, 32, stream));
    scatter_matched_kernel<<<px_grid, k_threads, 0, stream>>>(idx_sorted, ref_sorted, c_ch, blend_orig,
                                                              static_cast<int>(n_px));
    CUDA_CHECK(cudaGetLastError());
  };

  match_channel(c_a, s_a, 0.0f);
  match_channel(c_b, s_b, 0.0f);
  match_channel(c_l, s_l, k_lab_lum_weight);

  lab_planar_to_rgb_kernel<<<px_grid, k_threads, 0, stream>>>(c_l, c_a, c_b, out_hwc, static_cast<int>(n_px));
  CUDA_CHECK(cudaGetLastError());
}

}
