#include "models/relayvsr/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/philox.cuh"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::models::relayvsr::ops {
namespace {

constexpr int k_threads = 256;
constexpr int k_flash_res_cols = 768;
constexpr float k_bf16_tiny = 1.17549435e-38f;

__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + __expf(-v)); }

template <int Unshuffle, int Upsample>
__global__ void u8_to_lq_kernel(const std::uint8_t* __restrict__ rgb_u8, __nv_bfloat16* __restrict__ out_rows,
                                int frames, int h_in, int w_in, int h_lat, int w_lat) {
  constexpr int k_cols = 3 * Unshuffle * Unshuffle;
  const std::size_t total = std::size_t(frames) * h_lat * w_lat * k_cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const std::size_t row = idx / k_cols;
  const int col = int(idx - row * k_cols);
  const int c = col / (Unshuffle * Unshuffle);
  const int rem_c = col - c * (Unshuffle * Unshuffle);
  const int dy = rem_c / Unshuffle;
  const int dx = rem_c - dy * Unshuffle;

  const int lx = int(row % w_lat);
  const std::size_t rem_r = row / w_lat;
  const int ly = int(rem_r % h_lat);
  const int f = int(rem_r / h_lat);
  const std::uint8_t* plane = rgb_u8 + std::size_t(f) * h_in * w_in * 3;

  float val;
  if constexpr (Upsample == 1) {
    const int sy = min(ly * Unshuffle + dy, h_in - 1);
    const int sx = min(lx * Unshuffle + dx, w_in - 1);
    val = float(plane[(std::size_t(sy) * w_in + sx) * 3 + c]);
  } else {
    const float fy = fmaf(float(ly * Unshuffle + dy) + 0.5f, 1.0f / float(Upsample), -0.5f);
    const float fx = fmaf(float(lx * Unshuffle + dx) + 0.5f, 1.0f / float(Upsample), -0.5f);
    const float y0f = floorf(fy), x0f = floorf(fx);
    const float wy = fy - y0f, wx = fx - x0f;
    const int y0 = min(max(int(y0f), 0), h_in - 1), y1 = min(max(int(y0f) + 1, 0), h_in - 1);
    const int x0 = min(max(int(x0f), 0), w_in - 1), x1 = min(max(int(x0f) + 1, 0), w_in - 1);
    const float v00 = float(plane[(std::size_t(y0) * w_in + x0) * 3 + c]);
    const float v01 = float(plane[(std::size_t(y0) * w_in + x1) * 3 + c]);
    const float v10 = float(plane[(std::size_t(y1) * w_in + x0) * 3 + c]);
    const float v11 = float(plane[(std::size_t(y1) * w_in + x1) * 3 + c]);
    const float top = fmaf(v01 - v00, wx, v00);
    const float bot = fmaf(v11 - v10, wx, v10);
    val = fmaf(bot - top, wy, top);
  }
  out_rows[idx] = __float2bfloat16_rn(fmaf(val, 2.0f / 255.0f, -1.0f));
}

__global__ void __launch_bounds__(k_threads)
    rms_norm_silu_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                         __nv_bfloat16* __restrict__ out, int cols, float eps) {
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const __nv_bfloat16* xr = x + std::size_t(row) * cols;
  __nv_bfloat16* yr = out + std::size_t(row) * cols;
  __shared__ float smem[k_threads / 32];

  float ss = 0.0f;
  for (int c = tid; c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<k_threads>(ss, smem) / float(cols) + eps);
  for (int c = tid; c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]) * inv * __bfloat162float(weight[c]);
    yr[c] = __float2bfloat16_rn(silu_f32(v));
  }
}

__global__ void patch_gather_2x2_f32_kernel(const float* __restrict__ x_cthw, float* __restrict__ out_f32,
                                            int total_frames, int start_frame, int frames, int h_lat, int w_lat,
                                            int channels) {
  const int hp = h_lat >> 1;
  const int wp = w_lat >> 1;
  const int cols = channels * 4;
  const std::size_t total = std::size_t(frames) * hp * wp * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const std::size_t tok = idx / cols;
  const int col = int(idx - tok * cols);
  const int c = col >> 2;
  const int dh = (col >> 1) & 1;
  const int dw = col & 1;

  const int pw = int(tok % wp);
  const std::size_t rem = tok / wp;
  const int ph = int(rem % hp);
  const int f = int(rem / hp);

  const int hh = (ph << 1) + dh;
  const int ww = (pw << 1) + dw;
  out_f32[idx] = x_cthw[((std::size_t(c) * total_frames + (start_frame + f)) * h_lat + hh) * w_lat + ww];
}

__global__ void add_f32_bias_to_bf16_sum_kernel(__nv_bfloat16* __restrict__ dst_bf16,
                                                const float* __restrict__ patch_f32, const float* __restrict__ bias_f32,
                                                int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % cols);
  const __nv_bfloat16 patch_bf = __float2bfloat16_rn(patch_f32[idx] + bias_f32[c]);
  dst_bf16[idx] = __float2bfloat16_rn(__bfloat162float(dst_bf16[idx]) + __bfloat162float(patch_bf));
}

__global__ void stage_wan_block_mod_kernel(const __nv_bfloat16* __restrict__ e0_6d,
                                           const __nv_bfloat16* __restrict__ blk_mod_6d, float* __restrict__ out_6d,
                                           int dim) {
  const int d = int(blockIdx.x) * k_threads + threadIdx.x;
  if (d >= dim) return;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int idx = k * dim + d;
    out_6d[idx] = __bfloat162float(blk_mod_6d[idx]) + __bfloat162float(e0_6d[idx]);
  }
}

__global__ void stage_wan_head_mod_kernel(const __nv_bfloat16* __restrict__ e_1d,
                                          const __nv_bfloat16* __restrict__ head_mod_2d, float* __restrict__ out_shift,
                                          float* __restrict__ out_scale, int dim) {
  const int d = int(blockIdx.x) * k_threads + threadIdx.x;
  if (d >= dim) return;
  const float ev = __bfloat162float(e_1d[d]);
  out_shift[d] = __bfloat162float(head_mod_2d[d]) + ev;
  out_scale[d] = __bfloat162float(head_mod_2d[dim + d]) + ev;
}

__global__ void __launch_bounds__(k_threads)
    full_rmsnorm_rope_hd128_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                   const float2* __restrict__ rope, int dim, float eps) {
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int pairs = dim >> 1;
  auto* xr2 = reinterpret_cast<__nv_bfloat162*>(x + std::size_t(row) * dim);
  const auto* wr2 = reinterpret_cast<const __nv_bfloat162*>(weight);
  const float2* row_rope = rope ? (rope + std::size_t(row) * 64) : nullptr;
  __shared__ float smem[k_threads / 32];
  __shared__ float2 s_rope[64];
  if (row_rope != nullptr && tid < 64) s_rope[tid] = row_rope[tid];

  if (pairs <= k_threads * 4) {
    float2 vals[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int p = tid + i * k_threads;
      if (p < pairs) {
        const float2 v = __bfloat1622float2(xr2[p]);
        vals[i] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
      }
    }
    const float inv = rsqrtf(kernels::block_reduce_sum<k_threads>(ss, smem) / float(dim) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int p = tid + i * k_threads;
      if (p < pairs) {
        const float2 w = __bfloat1622float2(wr2[p]);
        float y0 = vals[i].x * inv * w.x;
        float y1 = vals[i].y * inv * w.y;
        if (row_rope != nullptr) {
          const float2 cs = s_rope[p & 63];
          const float r0 = fmaf(y0, cs.x, -(y1 * cs.y));
          const float r1 = fmaf(y0, cs.y, y1 * cs.x);
          y0 = r0;
          y1 = r1;
        }
        xr2[p] = __floats2bfloat162_rn(y0, y1);
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int p = tid; p < pairs; p += k_threads) {
    const float2 v = __bfloat1622float2(xr2[p]);
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<k_threads>(ss, smem) / float(dim) + eps);
  for (int p = tid; p < pairs; p += k_threads) {
    const float2 v = __bfloat1622float2(xr2[p]);
    const float2 w = __bfloat1622float2(wr2[p]);
    float y0 = v.x * inv * w.x;
    float y1 = v.y * inv * w.y;
    if (row_rope != nullptr) {
      const float2 cs = s_rope[p & 63];
      const float r0 = fmaf(y0, cs.x, -(y1 * cs.y));
      const float r1 = fmaf(y0, cs.y, y1 * cs.x);
      y0 = r0;
      y1 = r1;
    }
    xr2[p] = __floats2bfloat162_rn(y0, y1);
  }
}

__global__ void __launch_bounds__(k_threads)
    kv_cache_quantize_hd128_kernel(const __nv_bfloat16* __restrict__ src_k, const __nv_bfloat16* __restrict__ src_v,
                                   std::int8_t* __restrict__ cache_k, __nv_bfloat16* __restrict__ scale_k,
                                   std::int8_t* __restrict__ cache_v, __nv_bfloat16* __restrict__ scale_v,
                                   int src_frame0, int store_new, int dst_offset, int hw, int heads) {
  constexpr int k_warps_per_blk = k_threads / 32;
  const int warp_in_blk = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const std::size_t total_rows = std::size_t(store_new) * hw * heads;
  const std::size_t wid = std::size_t(blockIdx.x) * k_warps_per_blk + warp_in_blk;
  if (wid >= total_rows * 2) return;

  const bool is_v = (wid >= total_rows);
  const std::size_t row = is_v ? (wid - total_rows) : wid;
  const int per_frame = hw * heads;
  const int f_rel = int(row / per_frame);
  const int pos_head = int(row - std::size_t(f_rel) * per_frame);

  const std::size_t src_row = std::size_t(src_frame0 + f_rel) * per_frame + pos_head;
  const std::size_t dst_row = std::size_t(dst_offset + f_rel) * per_frame + pos_head;
  const __nv_bfloat16* src = (is_v ? src_v : src_k) + src_row * 128;
  std::int8_t* dst = (is_v ? cache_v : cache_k) + dst_row * 128;
  __nv_bfloat16* sc_out = (is_v ? scale_v : scale_k) + dst_row;

  const uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
  const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b2[0]);
  const float2 f1 = __bfloat1622float2(b2[1]);
  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = kernels::warp_reduce_max(amax);

  const float sc_raw = fmaxf(amax * (1.0f / 127.0f), k_bf16_tiny);
  const __nv_bfloat16 sc_bf = __float2bfloat16_rn(sc_raw);
  if (lane == 0) *sc_out = sc_bf;
  const float inv = 1.0f / __bfloat162float(sc_bf);

  auto q_i8 = [&](float v) -> std::int8_t {
    const float r = fminf(fmaxf(rintf(v * inv), -127.0f), 127.0f);
    return static_cast<std::int8_t>(static_cast<int>(r));
  };
  char4 q4;
  q4.x = q_i8(f0.x);
  q4.y = q_i8(f0.y);
  q4.z = q_i8(f1.x);
  q4.w = q_i8(f1.y);
  reinterpret_cast<char4*>(dst)[lane] = q4;
}

__global__ void __launch_bounds__(k_threads)
    kv_cache_dequantize_hd128_kernel(const std::int8_t* __restrict__ cache_k, const __nv_bfloat16* __restrict__ scale_k,
                                     const std::int8_t* __restrict__ cache_v, const __nv_bfloat16* __restrict__ scale_v,
                                     __nv_bfloat16* __restrict__ dst_k, __nv_bfloat16* __restrict__ dst_v,
                                     std::size_t total_rows) {
  constexpr int k_warps_per_blk = k_threads / 32;
  const int warp_in_blk = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const std::size_t wid = std::size_t(blockIdx.x) * k_warps_per_blk + warp_in_blk;
  if (wid >= total_rows * 2) return;

  const bool is_v = (wid >= total_rows);
  const std::size_t row = is_v ? (wid - total_rows) : wid;
  const std::int8_t* src = (is_v ? cache_v : cache_k) + row * 128;
  const float sc = __bfloat162float((is_v ? scale_v : scale_k)[row]);
  __nv_bfloat16* dst = (is_v ? dst_v : dst_k) + row * 128;

  const char4 q4 = reinterpret_cast<const char4*>(src)[lane];
  uint2 out;
  auto* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
  b2[0] = __floats2bfloat162_rn(float(q4.x) * sc, float(q4.y) * sc);
  b2[1] = __floats2bfloat162_rn(float(q4.z) * sc, float(q4.w) * sc);
  reinterpret_cast<uint2*>(dst)[lane] = out;
}

__global__ void unpatchify_and_flow_step_kernel(const __nv_bfloat16* __restrict__ head_out,
                                                const float* __restrict__ x1_cthw, __nv_bfloat16* __restrict__ z0_fhwc,
                                                float* __restrict__ v_out_cthw, int total_frames, int start_frame,
                                                int frames, int h_lat, int w_lat, int channels) {
  const int hp = h_lat >> 1;
  const int wp = w_lat >> 1;
  const std::size_t total = std::size_t(frames) * h_lat * w_lat * channels;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int ww = int(rem % w_lat);
  rem /= w_lat;
  const int hh = int(rem % h_lat);
  const int f = int(rem / h_lat);

  const int ph = hh >> 1;
  const int pw = ww >> 1;
  const int dh = hh & 1;
  const int dw = ww & 1;
  const std::size_t tok = (std::size_t(f) * hp + ph) * wp + pw;
  const int col = ((dh << 1) | dw) * channels + c;
  const float v = __bfloat162float(head_out[tok * (4 * channels) + col]);
  const std::size_t cthw_idx = ((std::size_t(c) * total_frames + (start_frame + f)) * h_lat + hh) * w_lat + ww;
  if (v_out_cthw != nullptr) v_out_cthw[cthw_idx] = v;
  if (z0_fhwc != nullptr) {
    const std::size_t dst_idx = ((std::size_t(start_frame + f) * h_lat + hh) * w_lat + ww) * channels + c;
    z0_fhwc[dst_idx] = __float2bfloat16_rn(x1_cthw[cthw_idx] - v);
  }
}

__global__ void u8_to_lr_padded_kernel(const std::uint8_t* __restrict__ rgb_u8, __nv_bfloat16* __restrict__ out_bf16,
                                       int frames, int h_in, int w_in, int h_lq, int w_lq) {
  const std::size_t total = std::size_t(frames) * h_lq * w_lq * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_lq);
  rem /= w_lq;
  const int y = int(rem % h_lq);
  const int f = int(rem / h_lq);

  const int sy = min(y, h_in - 1);
  const int sx = min(x, w_in - 1);
  const std::uint8_t px = rgb_u8[((std::size_t(f) * h_in + sy) * w_in + sx) * 3 + c];
  out_bf16[idx] = __float2bfloat16_rn(float(px) * (2.0f / 255.0f) - 1.0f);
}

__global__ void __launch_bounds__(256)
    conv2d_3ch_s2_silu_c64_kernel(const __nv_bfloat16* __restrict__ x_hwc3, const __nv_bfloat16* __restrict__ w_ohwi,
                                  const float* __restrict__ bias_f32, __nv_bfloat16* __restrict__ out_hwc, int h_in,
                                  int w_in, int h_out, int w_out) {
  __shared__ __nv_bfloat16 s_w[64][28];
  __shared__ float s_b[64];
  __shared__ float s_patch[4][28];

  const int co = int(threadIdx.x);
  const int ty = int(threadIdx.y);
  const int tid = ty * 64 + co;
  for (int idx = tid; idx < 64 * 27; idx += 256) {
    const int o = idx / 27;
    const int k = idx - o * 27;
    s_w[o][k] = w_ohwi[idx];
  }
  if (tid < 64) s_b[tid] = bias_f32[tid];
  __syncthreads();

  const int total_pix = h_out * w_out;
  const int base_pix = int(blockIdx.x) * 16;
  const float bias = s_b[co];
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    const int pix = base_pix + grp * 4 + ty;
    if (co < 27) {
      float val = 0.0f;
      if (pix < total_pix) {
        const int oh = pix / w_out;
        const int ow = pix - oh * w_out;
        const int c = co % 3;
        const int tap = co / 3;
        const int kh = tap / 3;
        const int kw = tap - kh * 3;
        const int ih = oh * 2 + kh - 1;
        const int iw = ow * 2 + kw - 1;
        if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
          val = __bfloat162float(x_hwc3[(std::size_t(ih) * w_in + iw) * 3 + c]);
        }
      }
      s_patch[ty][co] = val;
    }
    __syncthreads();
    if (pix < total_pix) {
      float acc = bias;
#pragma unroll
      for (int k = 0; k < 27; ++k) {
        acc = fmaf(s_patch[ty][k], __bfloat162float(s_w[co][k]), acc);
      }
      out_hwc[std::size_t(pix) * 64 + co] = __float2bfloat16_rn(silu_f32(acc));
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(k_threads)
    rms_norm_add_embed_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                              const __nv_bfloat16* __restrict__ embed, __nv_bfloat16* __restrict__ out, int rows,
                              int cols, float eps) {
  constexpr int k_warps_per_blk = k_threads / 32;
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int row = int(blockIdx.x) * k_warps_per_blk + warp;
  if (row >= rows) return;

  const int pairs = cols >> 1;
  const auto* xr2 = reinterpret_cast<const __nv_bfloat162*>(x + std::size_t(row) * cols);
  const auto* wr2 = reinterpret_cast<const __nv_bfloat162*>(weight);
  const auto* er2 = embed ? reinterpret_cast<const __nv_bfloat162*>(embed) : nullptr;
  auto* yr2 = reinterpret_cast<__nv_bfloat162*>(out + std::size_t(row) * cols);

  float ss = 0.0f;
  for (int p = lane; p < pairs; p += 32) {
    const float2 v = __bfloat1622float2(xr2[p]);
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
  }
  const float inv = rsqrtf(kernels::warp_reduce_sum(ss) / float(cols) + eps);
  for (int p = lane; p < pairs; p += 32) {
    const float2 v = __bfloat1622float2(xr2[p]);
    const float2 w = __bfloat1622float2(wr2[p]);
    float y0 = v.x * inv * w.x;
    float y1 = v.y * inv * w.y;
    if (er2 != nullptr) {
      const float2 e = __bfloat1622float2(er2[p]);
      y0 = __bfloat162float(__float2bfloat16_rn(y0)) + e.x;
      y1 = __bfloat162float(__float2bfloat16_rn(y1)) + e.y;
    }
    yr2[p] = __floats2bfloat162_rn(y0, y1);
  }
}

__global__ void __launch_bounds__(k_threads)
    apply_rope_hd64_kernel(const __nv_bfloat16* __restrict__ src, const float2* __restrict__ rope,
                           __nv_bfloat16* __restrict__ dst, int rows, int heads) {
  constexpr int k_warps_per_blk = k_threads / 32;
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int row = int(blockIdx.x) * k_warps_per_blk + warp;
  if (row >= rows) return;

  const float2 cs = rope[std::size_t(row) * 32 + lane];
  const std::size_t base = std::size_t(row) * heads * 64;
  for (int h = 0; h < heads; ++h) {
    const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(src + base + std::size_t(h) * 64);
    auto* d2 = reinterpret_cast<__nv_bfloat162*>(dst + base + std::size_t(h) * 64);
    const float2 v = __bfloat1622float2(s2[lane]);
    d2[lane] = __floats2bfloat162_rn(fmaf(v.x, cs.x, -(v.y * cs.y)), fmaf(v.x, cs.y, v.y * cs.x));
  }
}

__global__ void __launch_bounds__(128, 4)
    qkv_rope_norm_hd64_kernel(const __nv_bfloat16* __restrict__ qkv_in, const __nv_bfloat16* __restrict__ key_norm,
                              const __nv_bfloat16* __restrict__ val_norm, const float2* __restrict__ rope,
                              __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_raw_out,
                              __nv_bfloat16* __restrict__ k_rot_out, __nv_bfloat16* __restrict__ v_out, int q_heads,
                              int kv_heads, float eps) {
  const int row = int(blockIdx.x);
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;

  const int q_dim = q_heads * 64;
  const int kv_dim = kv_heads * 64;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const __nv_bfloat16* row_in = qkv_in + std::size_t(row) * qkv_stride;

  const float2 cs = rope[std::size_t(row) * 32 + lane];
  const float2 kw = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(key_norm)[lane]);
  const float2 vw = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(val_norm)[lane]);

  __nv_bfloat16* q_row = q_out + std::size_t(row) * q_dim;
  for (int h = warp; h < q_heads; h += 4) {
    const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(row_in + h * 64);
    auto* d2 = reinterpret_cast<__nv_bfloat162*>(q_row + h * 64);
    const float2 v = __bfloat1622float2(s2[lane]);
    d2[lane] = __floats2bfloat162_rn(fmaf(v.x, cs.x, -(v.y * cs.y)), fmaf(v.x, cs.y, v.y * cs.x));
  }

  const __nv_bfloat16* k_in = row_in + q_dim;
  const __nv_bfloat16* v_in = k_in + kv_dim;
  __nv_bfloat16* k_raw_row = k_raw_out ? (k_raw_out + std::size_t(row) * kv_dim) : nullptr;
  __nv_bfloat16* k_rot_row = k_rot_out + std::size_t(row) * kv_dim;
  __nv_bfloat16* v_row = v_out + std::size_t(row) * kv_dim;

  for (int h = warp; h < kv_heads; h += 4) {
    const auto* ks2 = reinterpret_cast<const __nv_bfloat162*>(k_in + h * 64);
    const float2 kv = __bfloat1622float2(ks2[lane]);
    const float kss = kernels::warp_reduce_sum(kv.x * kv.x + kv.y * kv.y);
    const float kinv = rsqrtf(kss * (1.0f / 64.0f) + eps);
    const __nv_bfloat162 knorm = __floats2bfloat162_rn(kv.x * kinv * kw.x, kv.y * kinv * kw.y);
    if (k_raw_row != nullptr) {
      reinterpret_cast<__nv_bfloat162*>(k_raw_row + h * 64)[lane] = knorm;
    }
    const float2 kn = __bfloat1622float2(knorm);
    reinterpret_cast<__nv_bfloat162*>(k_rot_row + h * 64)[lane] =
        __floats2bfloat162_rn(fmaf(kn.x, cs.x, -(kn.y * cs.y)), fmaf(kn.x, cs.y, kn.y * cs.x));

    const auto* vs2 = reinterpret_cast<const __nv_bfloat162*>(v_in + h * 64);
    const float2 vv = __bfloat1622float2(vs2[lane]);
    const float vss = kernels::warp_reduce_sum(vv.x * vv.x + vv.y * vv.y);
    const float vinv = rsqrtf(vss * (1.0f / 64.0f) + eps);
    reinterpret_cast<__nv_bfloat162*>(v_row + h * 64)[lane] =
        __floats2bfloat162_rn(vv.x * vinv * vw.x, vv.y * vinv * vw.y);
  }
}

// Keys cubic, a = -0.75: at Scale 2 both phases are ieee-exact dyadic, matching the x2 table they replace.
template <int Scale>
__device__ __forceinline__ int bicubic_taps(int p, float (&w)[4]) {
  constexpr float k_a = -0.75f;
  const float src = fmaf(float(p) + 0.5f, 1.0f / float(Scale), -0.5f);
  const float base = floorf(src);
  const float t = src - base, u = 1.0f - t, t1 = t + 1.0f;
  w[0] = ((k_a * t1 - 5.0f * k_a) * t1 + 8.0f * k_a) * t1 - 4.0f * k_a;
  w[1] = ((k_a + 2.0f) * t - (k_a + 3.0f)) * t * t + 1.0f;
  w[2] = ((k_a + 2.0f) * u - (k_a + 3.0f)) * u * u + 1.0f;
  w[3] = 1.0f - w[0] - w[1] - w[2];
  return int(base) - 1;
}

template <int Scale>
__device__ __forceinline__ void eval_bicubic_pixel(const __nv_bfloat16* __restrict__ lr_padded, int h_lq, int w_lq,
                                                   int y, int x, float (&out_rgb)[3]) {
  float wy4[4], wx4[4];
  const int ky0 = bicubic_taps<Scale>(y, wy4);
  const int kx0 = bicubic_taps<Scale>(x, wx4);

  int xs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) xs[j] = min(max(kx0 + j, 0), w_lq - 1);

  float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int sy = min(max(ky0 + i, 0), h_lq - 1);
    const __nv_bfloat16* row_ptr = lr_padded + std::size_t(sy) * w_lq * 3;
    float row_acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat16* px = row_ptr + std::size_t(xs[j]) * 3;
      row_acc[0] = fmaf(__bfloat162float(px[0]), wx4[j], row_acc[0]);
      row_acc[1] = fmaf(__bfloat162float(px[1]), wx4[j], row_acc[1]);
      row_acc[2] = fmaf(__bfloat162float(px[2]), wx4[j], row_acc[2]);
    }
    acc[0] = fmaf(row_acc[0], wy4[i], acc[0]);
    acc[1] = fmaf(row_acc[1], wy4[i], acc[1]);
    acc[2] = fmaf(row_acc[2], wy4[i], acc[2]);
  }
  out_rgb[0] = acc[0];
  out_rgb[1] = acc[1];
  out_rgb[2] = acc[2];
}

// smem halo is 16 / Scale + 4: the cta's 16x16 tile plus the cubic's two taps each side, or s_lr overruns.
template <int Scale>
__global__ void __launch_bounds__(256)
    fused_residual_bicubic_u8_kernel(const __nv_bfloat16* __restrict__ res_tokens,
                                     const __nv_bfloat16* __restrict__ lr_padded,
                                     std::uint8_t* __restrict__ out_rgb_u8, int h_lat, int w_lat, int out_h,
                                     int out_w, float detail) {
  constexpr int k_stride = 16 / Scale;
  constexpr int k_halo = k_stride + 4;
  __shared__ float s_lr[k_halo][k_halo][3];
  const int h_lq = h_lat * k_stride;
  const int w_lq = w_lat * k_stride;
  const int tile_x0 = int(blockIdx.x) * 16;
  const int tile_y0 = int(blockIdx.y) * 16;
  const int kx_base = tile_x0 / Scale - 2;
  const int ky_base = tile_y0 / Scale - 2;
  const int tid = int(threadIdx.y) * 16 + int(threadIdx.x);
  if (tid < k_halo * k_halo) {
    const int sy_l = tid / k_halo;
    const int sx_l = tid - sy_l * k_halo;
    const int sy = min(max(ky_base + sy_l, 0), h_lq - 1);
    const int sx = min(max(kx_base + sx_l, 0), w_lq - 1);
    const __nv_bfloat16* px = lr_padded + (std::size_t(sy) * w_lq + sx) * 3;
    s_lr[sy_l][sx_l][0] = __bfloat162float(px[0]);
    s_lr[sy_l][sx_l][1] = __bfloat162float(px[1]);
    s_lr[sy_l][sx_l][2] = __bfloat162float(px[2]);
  }
  __syncthreads();

  const int x = tile_x0 + int(threadIdx.x);
  const int y = tile_y0 + int(threadIdx.y);
  if (x >= out_w || y >= out_h) return;

  float wy4[4], wx4[4];
  const int ly0 = bicubic_taps<Scale>(y, wy4) - ky_base;
  const int lx0 = bicubic_taps<Scale>(x, wx4) - kx_base;

  float rgb[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float row_acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      row_acc[0] = fmaf(s_lr[ly0 + i][lx0 + j][0], wx4[j], row_acc[0]);
      row_acc[1] = fmaf(s_lr[ly0 + i][lx0 + j][1], wx4[j], row_acc[1]);
      row_acc[2] = fmaf(s_lr[ly0 + i][lx0 + j][2], wx4[j], row_acc[2]);
    }
    rgb[0] = fmaf(row_acc[0], wy4[i], rgb[0]);
    rgb[1] = fmaf(row_acc[1], wy4[i], rgb[1]);
    rgb[2] = fmaf(row_acc[2], wy4[i], rgb[2]);
  }

  if (detail != 0.0f && res_tokens != nullptr) {
    const int ly = y >> 4;
    const int lx = x >> 4;
    const int sub = ((y & 15) << 4) | (x & 15);
    const __nv_bfloat16* tok = res_tokens + (std::size_t(ly) * w_lat + lx) * k_flash_res_cols;
    rgb[0] = fmaf(__bfloat162float(tok[0 * 256 + sub]), detail, rgb[0]);
    rgb[1] = fmaf(__bfloat162float(tok[1 * 256 + sub]), detail, rgb[1]);
    rgb[2] = fmaf(__bfloat162float(tok[2 * 256 + sub]), detail, rgb[2]);
  }

  std::uint8_t* dst = out_rgb_u8 + (std::size_t(y) * out_w + x) * 3;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float u = fminf(fmaxf((rgb[c] + 1.0f) * 0.5f, 0.0f), 1.0f);
    dst[c] = static_cast<std::uint8_t>(u * 255.0f + 0.5f);
  }
}

template <int Scale>
__global__ void fused_residual_bicubic_f32_kernel(const __nv_bfloat16* __restrict__ res_tokens,
                                                  const __nv_bfloat16* __restrict__ lr_padded,
                                                  float* __restrict__ out_chw_f32, int h_lat, int w_lat, int out_h,
                                                  int out_w, float detail) {
  const int x = int(blockIdx.x) * 16 + int(threadIdx.x);
  const int y = int(blockIdx.y) * 16 + int(threadIdx.y);
  if (x >= out_w || y >= out_h) return;

  float rgb[3];
  eval_bicubic_pixel<Scale>(lr_padded, h_lat * (16 / Scale), w_lat * (16 / Scale), y, x, rgb);

  if (detail != 0.0f && res_tokens != nullptr) {
    const int ly = y >> 4;
    const int lx = x >> 4;
    const int sub = ((y & 15) << 4) | (x & 15);
    const __nv_bfloat16* tok = res_tokens + (std::size_t(ly) * w_lat + lx) * k_flash_res_cols;
    rgb[0] = fmaf(__bfloat162float(tok[0 * 256 + sub]), detail, rgb[0]);
    rgb[1] = fmaf(__bfloat162float(tok[1 * 256 + sub]), detail, rgb[1]);
    rgb[2] = fmaf(__bfloat162float(tok[2 * 256 + sub]), detail, rgb[2]);
  }

  const std::size_t hw = std::size_t(out_h) * out_w;
  const std::size_t pos = std::size_t(y) * out_w + x;
  out_chw_f32[0 * hw + pos] = rgb[0];
  out_chw_f32[1 * hw + pos] = rgb[1];
  out_chw_f32[2 * hw + pos] = rgb[2];
}

}

void u8_to_lq(const std::uint8_t* rgb_u8, __nv_bfloat16* out_rows, int frames, int h_in, int w_in, int h_lat,
              int w_lat, int upscale_factor, cudaStream_t stream) {
  TELA_CHECK(rgb_u8 && out_rows && frames > 0 && h_in > 0 && w_in > 0 && h_lat > 0 && w_lat > 0 &&
                 (upscale_factor == 2 || upscale_factor == 4),
             "relayvsr::u8_to_lq: invalid args");
  const int unshuffle = 4 * upscale_factor;
  const std::size_t total = std::size_t(frames) * h_lat * w_lat * 3 * unshuffle * unshuffle;
  const unsigned grid = blocks_for(total, k_threads);
  if (upscale_factor == 2)
    u8_to_lq_kernel<8, 1><<<grid, k_threads, 0, stream>>>(rgb_u8, out_rows, frames, h_in, w_in, h_lat, w_lat);
  else
    u8_to_lq_kernel<16, 4><<<grid, k_threads, 0, stream>>>(rgb_u8, out_rows, frames, h_in, w_in, h_lat, w_lat);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, int rows, int cols,
                   float eps, cudaStream_t stream) {
  TELA_CHECK(x && weight && out && rows > 0 && cols > 0, "relayvsr::rms_norm_silu: invalid args");
  rms_norm_silu_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, weight, out, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void patch_gather_2x2_f32(const float* x_cthw, float* out_f32, int total_frames, int start_frame, int frames, int h_lat,
                          int w_lat, int channels, cudaStream_t stream) {
  TELA_CHECK(x_cthw && out_f32 && total_frames > 0 && start_frame >= 0 && frames > 0 &&
               start_frame + frames <= total_frames && h_lat > 0 && w_lat > 0 && (h_lat % 2) == 0 && (w_lat % 2) == 0 &&
               channels > 0,
           "relayvsr::patch_gather_2x2_f32: invalid args");
  const std::size_t total = std::size_t(frames) * (h_lat >> 1) * (w_lat >> 1) * channels * 4;
  patch_gather_2x2_f32_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x_cthw, out_f32, total_frames, start_frame, frames, h_lat, w_lat, channels);
  CUDA_CHECK(cudaGetLastError());
}

void add_f32_bias_to_bf16_sum(__nv_bfloat16* dst_bf16, const float* patch_f32, const float* bias_f32, int rows,
                              int cols, cudaStream_t stream) {
  TELA_CHECK(dst_bf16 && patch_f32 && bias_f32 && rows > 0 && cols > 0,
           "relayvsr::add_f32_bias_to_bf16_sum: invalid args");
  const std::size_t total = std::size_t(rows) * cols;
  add_f32_bias_to_bf16_sum_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(dst_bf16, patch_f32, bias_f32,
                                                                                          rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void stage_wan_block_mod(const __nv_bfloat16* e0_6d, const __nv_bfloat16* blk_mod_6d, float* out_6d, int dim,
                         cudaStream_t stream) {
  TELA_CHECK(e0_6d && blk_mod_6d && out_6d && dim > 0, "relayvsr::stage_wan_block_mod: invalid args");
  stage_wan_block_mod_kernel<<<blocks_for(static_cast<std::size_t>(dim), k_threads), k_threads, 0, stream>>>(
      e0_6d, blk_mod_6d, out_6d, dim);
  CUDA_CHECK(cudaGetLastError());
}

void stage_wan_head_mod(const __nv_bfloat16* e_1d, const __nv_bfloat16* head_mod_2d, float* out_shift, float* out_scale,
                        int dim, cudaStream_t stream) {
  TELA_CHECK(e_1d && head_mod_2d && out_shift && out_scale && dim > 0, "relayvsr::stage_wan_head_mod: invalid args");
  stage_wan_head_mod_kernel<<<blocks_for(static_cast<std::size_t>(dim), k_threads), k_threads, 0, stream>>>(
      e_1d, head_mod_2d, out_shift, out_scale, dim);
  CUDA_CHECK(cudaGetLastError());
}

void full_rmsnorm_rope_hd128(__nv_bfloat16* x, const __nv_bfloat16* weight, const float2* rope, int rows, int dim,
                             float eps, cudaStream_t stream) {
  TELA_CHECK(x && weight && rows > 0 && dim > 0 && (dim % 128) == 0, "relayvsr::full_rmsnorm_rope_hd128: invalid args");
  full_rmsnorm_rope_hd128_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, weight, rope, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void kv_cache_quantize(const __nv_bfloat16* src_k, const __nv_bfloat16* src_v, std::int8_t* cache_k,
                       __nv_bfloat16* scale_k, std::int8_t* cache_v, __nv_bfloat16* scale_v, int src_frames,
                       int store_new, int dst_offset, int hw, int heads, int head_dim, cudaStream_t stream) {
  if (store_new <= 0) return;
  TELA_CHECK(src_k && src_v && cache_k && scale_k && cache_v && scale_v && head_dim == 128 && src_frames >= store_new &&
               dst_offset >= 0 && hw > 0 && heads > 0,
           "relayvsr::kv_cache_quantize: invalid args");
  constexpr int k_warps_per_blk = k_threads / 32;
  const std::size_t total_warps = std::size_t(store_new) * hw * heads * 2;
  kv_cache_quantize_hd128_kernel<<<blocks_for(total_warps, k_warps_per_blk), k_threads, 0, stream>>>(
      src_k, src_v, cache_k, scale_k, cache_v, scale_v, src_frames - store_new, store_new, dst_offset, hw, heads);
  CUDA_CHECK(cudaGetLastError());
}

void kv_cache_dequantize(const std::int8_t* cache_k, const __nv_bfloat16* scale_k, const std::int8_t* cache_v,
                         const __nv_bfloat16* scale_v, __nv_bfloat16* dst_k, __nv_bfloat16* dst_v, int past_frames,
                         int hw, int heads, int head_dim, cudaStream_t stream) {
  if (past_frames <= 0) return;
  TELA_CHECK(cache_k && scale_k && cache_v && scale_v && dst_k && dst_v && head_dim == 128 && hw > 0 && heads > 0,
           "relayvsr::kv_cache_dequantize: invalid args");
  constexpr int k_warps_per_blk = k_threads / 32;
  const std::size_t total_rows = std::size_t(past_frames) * hw * heads;
  kv_cache_dequantize_hd128_kernel<<<blocks_for(total_rows * 2, k_warps_per_blk), k_threads, 0, stream>>>(
      cache_k, scale_k, cache_v, scale_v, dst_k, dst_v, total_rows);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_and_flow_step(const __nv_bfloat16* head_out, const float* x1_cthw, __nv_bfloat16* z0_fhwc,
                              float* v_out_cthw, int total_frames, int start_frame, int frames, int h_lat, int w_lat,
                              int channels, cudaStream_t stream) {
  TELA_CHECK(head_out && (z0_fhwc != nullptr || v_out_cthw != nullptr) && (z0_fhwc == nullptr || x1_cthw != nullptr) &&
               total_frames > 0 && start_frame >= 0 && frames > 0 && start_frame + frames <= total_frames && h_lat > 0 &&
               w_lat > 0 && (h_lat % 2) == 0 && (w_lat % 2) == 0 && channels > 0,
           "relayvsr::unpatchify_and_flow_step: invalid args");
  const std::size_t total = std::size_t(frames) * h_lat * w_lat * channels;
  unpatchify_and_flow_step_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      head_out, x1_cthw, z0_fhwc, v_out_cthw, total_frames, start_frame, frames, h_lat, w_lat, channels);
  CUDA_CHECK(cudaGetLastError());
}

void u8_to_lr_padded(const std::uint8_t* rgb_u8, __nv_bfloat16* out_bf16, int frames, int h_in, int w_in, int h_lq,
                     int w_lq, cudaStream_t stream) {
  TELA_CHECK(rgb_u8 && out_bf16 && frames > 0 && h_in > 0 && w_in > 0 && h_lq >= h_in && w_lq >= w_in,
           "relayvsr::u8_to_lr_padded: invalid args");
  const std::size_t total = std::size_t(frames) * h_lq * w_lq * 3;
  u8_to_lr_padded_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(rgb_u8, out_bf16, frames, h_in, w_in,
                                                                                 h_lq, w_lq);
  CUDA_CHECK(cudaGetLastError());
}

void conv2d_3ch_s2_silu(const __nv_bfloat16* x_hwc3, const __nv_bfloat16* w_ohwi, const float* bias_f32,
                        __nv_bfloat16* out_hwc, int h_in, int w_in, int c_out, cudaStream_t stream) {
  TELA_CHECK(x_hwc3 && w_ohwi && bias_f32 && out_hwc && h_in > 0 && w_in > 0 && (h_in % 2) == 0 && (w_in % 2) == 0 &&
               c_out == 64,
           "relayvsr::conv2d_3ch_s2_silu: invalid args (c_out must be 64)");
  const int h_out = h_in >> 1;
  const int w_out = w_in >> 1;
  const int total_pix = h_out * w_out;
  const dim3 block(64, 4);
  const unsigned grid = static_cast<unsigned>((total_pix + 15) / 16);
  conv2d_3ch_s2_silu_c64_kernel<<<grid, block, 0, stream>>>(x_hwc3, w_ohwi, bias_f32, out_hwc, h_in, w_in, h_out,
                                                            w_out);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_add_embed(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* embed,
                        __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(x && weight && out && rows > 0 && cols > 0 && (cols % 2) == 0, "relayvsr::rms_norm_add_embed: invalid args");
  constexpr int k_warps_per_blk = k_threads / 32;
  rms_norm_add_embed_kernel<<<blocks_for(static_cast<std::size_t>(rows), k_warps_per_blk), k_threads, 0, stream>>>(
      x, weight, embed, out, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void apply_rope_hd64(const __nv_bfloat16* src, const float2* rope, __nv_bfloat16* dst, int rows, int heads,
                     cudaStream_t stream) {
  TELA_CHECK(src && rope && dst && rows > 0 && heads > 0, "relayvsr::apply_rope_hd64: invalid args");
  constexpr int k_warps_per_blk = k_threads / 32;
  apply_rope_hd64_kernel<<<blocks_for(static_cast<std::size_t>(rows), k_warps_per_blk), k_threads, 0, stream>>>(
      src, rope, dst, rows, heads);
  CUDA_CHECK(cudaGetLastError());
}

void qkv_rope_norm_hd64(const __nv_bfloat16* qkv_in, const __nv_bfloat16* key_norm, const __nv_bfloat16* val_norm,
                        const float2* rope, __nv_bfloat16* q_out, __nv_bfloat16* k_raw_out, __nv_bfloat16* k_rot_out,
                        __nv_bfloat16* v_out, int rows, int q_heads, int kv_heads, float eps, cudaStream_t stream) {
  TELA_CHECK(qkv_in && key_norm && val_norm && rope && q_out && k_rot_out && v_out && rows > 0 && q_heads > 0 &&
               kv_heads > 0,
           "relayvsr::qkv_rope_norm_hd64: invalid args");
  qkv_rope_norm_hd64_kernel<<<static_cast<unsigned>(rows), 128, 0, stream>>>(
      qkv_in, key_norm, val_norm, rope, q_out, k_raw_out, k_rot_out, v_out, q_heads, kv_heads, eps);
  CUDA_CHECK(cudaGetLastError());
}

void fused_residual_bicubic_u8(const __nv_bfloat16* res_tokens, const __nv_bfloat16* lr_padded,
                               std::uint8_t* out_rgb_u8, int h_lat, int w_lat, int out_h, int out_w, float detail,
                               int upscale_factor, cudaStream_t stream) {
  TELA_CHECK(lr_padded && out_rgb_u8 && h_lat > 0 && w_lat > 0 && out_h > 0 && out_w > 0 && out_h <= h_lat * 16 &&
                 out_w <= w_lat * 16 && (upscale_factor == 2 || upscale_factor == 4),
             "relayvsr::fused_residual_bicubic_u8: invalid args");
  const dim3 block(16, 16);
  const dim3 grid(static_cast<unsigned>((out_w + 15) / 16), static_cast<unsigned>((out_h + 15) / 16));
  if (upscale_factor == 2)
    fused_residual_bicubic_u8_kernel<2>
        <<<grid, block, 0, stream>>>(res_tokens, lr_padded, out_rgb_u8, h_lat, w_lat, out_h, out_w, detail);
  else
    fused_residual_bicubic_u8_kernel<4>
        <<<grid, block, 0, stream>>>(res_tokens, lr_padded, out_rgb_u8, h_lat, w_lat, out_h, out_w, detail);
  CUDA_CHECK(cudaGetLastError());
}

void fused_residual_bicubic_f32(const __nv_bfloat16* res_tokens, const __nv_bfloat16* lr_padded, float* out_chw_f32,
                                int h_lat, int w_lat, int out_h, int out_w, float detail, int upscale_factor,
                                cudaStream_t stream) {
  TELA_CHECK(lr_padded && out_chw_f32 && h_lat > 0 && w_lat > 0 && out_h > 0 && out_w > 0 && out_h <= h_lat * 16 &&
                 out_w <= w_lat * 16 && (upscale_factor == 2 || upscale_factor == 4),
             "relayvsr::fused_residual_bicubic_f32: invalid args");
  const dim3 block(16, 16);
  const dim3 grid(static_cast<unsigned>((out_w + 15) / 16), static_cast<unsigned>((out_h + 15) / 16));
  if (upscale_factor == 2)
    fused_residual_bicubic_f32_kernel<2>
        <<<grid, block, 0, stream>>>(res_tokens, lr_padded, out_chw_f32, h_lat, w_lat, out_h, out_w, detail);
  else
    fused_residual_bicubic_f32_kernel<4>
        <<<grid, block, 0, stream>>>(res_tokens, lr_padded, out_chw_f32, h_lat, w_lat, out_h, out_w, detail);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  if (count == 0) return;
  kernels::fill_normal_philox(out, count, seed, 0, stream);
}

}
