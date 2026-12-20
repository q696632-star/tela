#include "models/seedvr2/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/philox.cuh"

#include <cstddef>
#include <cstdint>

namespace tela::models::seedvr2::ops {
namespace {

constexpr int k_threads = 256;
constexpr int k_pack_warps = 4;
constexpr int k_pack_threads = k_pack_warps * 32;

__global__ void patchify_33ch_kernel(const float* __restrict__ x_cthw, const float* __restrict__ cond_cthw,
                                     __nv_bfloat16* __restrict__ out_tokens, int t, int h, int w) {
  const int hp = h >> 1;
  const int wp = w >> 1;
  const std::size_t num_tokens = std::size_t(t) * hp * wp;
  const std::size_t total = num_tokens * k_vid_in_patch_cols;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const std::size_t tok = idx / k_vid_in_patch_cols;
  const int col = int(idx - tok * k_vid_in_patch_cols);
  const int sub = col / k_vid_in_channels;
  const int ch = col - sub * k_vid_in_channels;
  const int dh = sub >> 1;
  const int dw = sub & 1;

  const int pw = int(tok % wp);
  const std::size_t rem = tok / wp;
  const int ph = int(rem % hp);
  const int tt = int(rem / hp);
  const int hh = (ph << 1) + dh;
  const int ww = (pw << 1) + dw;

  float v = 1.0f;
  if (ch < k_latent_channels) {
    const std::size_t off = ((std::size_t(ch) * t + tt) * h + hh) * w + ww;
    v = x_cthw[off];
  } else if (ch < 2 * k_latent_channels) {
    const std::size_t off = ((std::size_t(ch - k_latent_channels) * t + tt) * h + hh) * w + ww;
    v = cond_cthw[off];
  }
  out_tokens[idx] = from_f32<__nv_bfloat16>(v);
}

__global__ void unpatchify_16ch_kernel(const __nv_bfloat16* __restrict__ in_tokens, float* __restrict__ out_cthw, int t,
                                       int h, int w) {
  const int hp = h >> 1;
  const int wp = w >> 1;
  const std::size_t total = std::size_t(k_latent_channels) * t * h * w;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ww = int(idx % w);
  std::size_t rem = idx / w;
  const int hh = int(rem % h);
  rem /= h;
  const int tt = int(rem % t);
  const int ch = int(rem / t);

  const int ph = hh >> 1;
  const int pw = ww >> 1;
  const int dh = hh & 1;
  const int dw = ww & 1;
  const std::size_t tok = (std::size_t(tt) * hp + ph) * wp + pw;
  const int col = ((dh << 1) | dw) * k_latent_channels + ch;
  out_cthw[idx] = to_f32(in_tokens[tok * k_vid_out_patch_rows + col]);
}

__global__ void stage_ada_single_kernel(const __nv_bfloat16* __restrict__ emb_6d,
                                        const __nv_bfloat16* __restrict__ attn_shift,
                                        const __nv_bfloat16* __restrict__ attn_scale,
                                        const __nv_bfloat16* __restrict__ attn_gate,
                                        const __nv_bfloat16* __restrict__ mlp_shift,
                                        const __nv_bfloat16* __restrict__ mlp_scale,
                                        const __nv_bfloat16* __restrict__ mlp_gate, float* __restrict__ out_6d,
                                        int dim) {
  const int d = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  const int e0 = d * 6;
  out_6d[0 * dim + d] = to_f32(emb_6d[e0 + 0]) + to_f32(attn_shift[d]);
  out_6d[1 * dim + d] = (to_f32(emb_6d[e0 + 1]) + to_f32(attn_scale[d])) - 1.0f;
  out_6d[2 * dim + d] = to_f32(emb_6d[e0 + 2]) + to_f32(attn_gate[d]);
  out_6d[3 * dim + d] = to_f32(emb_6d[e0 + 3]) + to_f32(mlp_shift[d]);
  out_6d[4 * dim + d] = (to_f32(emb_6d[e0 + 4]) + to_f32(mlp_scale[d])) - 1.0f;
  out_6d[5 * dim + d] = to_f32(emb_6d[e0 + 5]) + to_f32(mlp_gate[d]);
}

__global__ void stage_vid_out_ada_kernel(const __nv_bfloat16* __restrict__ emb_6d,
                                         const __nv_bfloat16* __restrict__ out_shift,
                                         const __nv_bfloat16* __restrict__ out_scale, float* __restrict__ out_shift_f32,
                                         float* __restrict__ out_scale_f32, int dim) {
  const int d = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  const int e0 = d * 6;
  out_shift_f32[d] = to_f32(emb_6d[e0 + 0]) + to_f32(out_shift[d]);
  out_scale_f32[d] = (to_f32(emb_6d[e0 + 1]) + to_f32(out_scale[d])) - 1.0f;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v, unsigned half_mask) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(half_mask, v, off);
  return v;
}

template <RopeKind Kind>
__global__ void __launch_bounds__(k_pack_threads, 4)
    pack_window_qkv_hd128_kernel(const __nv_bfloat16* __restrict__ vid_qkv, const __nv_bfloat16* __restrict__ txt_qkv,
                                 const __nv_bfloat16* __restrict__ norm_q_vid,
                                 const __nv_bfloat16* __restrict__ norm_k_vid,
                                 const __nv_bfloat16* __restrict__ norm_q_txt,
                                 const __nv_bfloat16* __restrict__ norm_k_txt, const float* __restrict__ rope_freqs,
                                 const WindowRowMeta* __restrict__ row_meta, __nv_bfloat16* __restrict__ qkv_win,
                                 int heads, int rope_freqs_per_axis, int txt_len, float eps) {
  __shared__ float s_cos[64];
  __shared__ float s_sin[64];

  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const WindowRowMeta m = row_meta[row];
  const bool is_txt = (m.is_txt != 0);
  const int rot_pairs = 3 * rope_freqs_per_axis;

  if (tid < 64) {
    float c = 1.0f;
    float s = 0.0f;
    if (tid < rot_pairs) {
      if constexpr (Kind == RopeKind::mm_lang_3d) {
        const int axis = tid / rope_freqs_per_axis;
        const int fi = tid - axis * rope_freqs_per_axis;
        const float pos = is_txt ? float(m.ft)
                                 : ((axis == 0) ? float(txt_len + m.ft) : ((axis == 1) ? float(m.fh) : float(m.fw)));
        __sincosf(pos * __ldg(&rope_freqs[fi]), &s, &c);
      } else {
        if (!is_txt) {
          const int axis = tid / rope_freqs_per_axis;
          const int fi = tid - axis * rope_freqs_per_axis;
          const int idx_a = (axis == 0) ? m.ft : ((axis == 1) ? m.fh : m.fw);
          const int n_a = (axis == 0) ? m.win_t : ((axis == 1) ? m.win_h : m.win_w);
          const float pos = (n_a <= 1) ? -1.0f : (-1.0f + 2.0f * float(idx_a) / float(n_a - 1));
          __sincosf(pos * __ldg(&rope_freqs[fi]), &s, &c);
        }
      }
    }
    s_cos[tid] = c;
    s_sin[tid] = s;
  }
  __syncthreads();

  const int hw = tid >> 4;
  const int t = tid & 15;
  const unsigned half_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const int dim = heads * 128;
  const int d0 = t << 3;

  float nq[8], nk[8];
  kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>((is_txt ? norm_q_txt : norm_q_vid) + d0), nq);
  kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>((is_txt ? norm_k_txt : norm_k_vid) + d0), nk);

  float rc[4], rs[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    rc[p] = s_cos[(t << 2) + p];
    rs[p] = s_sin[(t << 2) + p];
  }

  const __nv_bfloat16* src_row = (is_txt ? txt_qkv : vid_qkv) + std::size_t(m.src_idx) * (3 * dim);
  __nv_bfloat16* dst_row = qkv_win + std::size_t(row) * (3 * dim);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  for (int head = hw; head < heads; head += 8) {
    const int h_off = head * 128 + d0;
    const uint4 q_raw = l2::ld_stream<l2::Evict::first>(src_row + 0 * dim + h_off, pol);
    const uint4 k_raw = l2::ld_stream<l2::Evict::first>(src_row + 1 * dim + h_off, pol);
    const uint4 v_raw = l2::ld_stream<l2::Evict::first>(src_row + 2 * dim + h_off, pol);
    l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(dst_row + 2 * dim + h_off), v_raw, pol);

    float q[8], k[8];
    kernels::unpack_bf16x8(q_raw, q);
    kernels::unpack_bf16x8(k_raw, k);

    float sq_q = 0.0f;
    float sq_k = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sq_q = fmaf(q[i], q[i], sq_q);
      sq_k = fmaf(k[i], k[i], sq_k);
    }
    const float inv_q = rsqrtf(half_warp_reduce_sum(sq_q, half_mask) * (1.0f / 128.0f) + eps);
    const float inv_k = rsqrtf(half_warp_reduce_sum(sq_k, half_mask) * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float q0 = q[2 * p] * inv_q * nq[2 * p];
      const float q1 = q[2 * p + 1] * inv_q * nq[2 * p + 1];
      const float k0 = k[2 * p] * inv_k * nk[2 * p];
      const float k1 = k[2 * p + 1] * inv_k * nk[2 * p + 1];
      q[2 * p] = q0 * rc[p] - q1 * rs[p];
      q[2 * p + 1] = q0 * rs[p] + q1 * rc[p];
      k[2 * p] = k0 * rc[p] - k1 * rs[p];
      k[2 * p + 1] = k0 * rs[p] + k1 * rc[p];
    }

    l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(dst_row + 0 * dim + h_off), kernels::pack_bf16x8(q), pol);
    l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(dst_row + 1 * dim + h_off), kernels::pack_bf16x8(k), pol);
  }
}

__global__ void __launch_bounds__(k_threads)
    unpack_vid_vec8_kernel(const uint4* __restrict__ out_win, const std::int32_t* __restrict__ scatter_src,
                           uint4* __restrict__ vid_out, int dim_vec8) {
  const int r = int(blockIdx.x);
  const int src_row = __ldg(&scatter_src[r]);
  const uint4* src = out_win + std::size_t(src_row) * dim_vec8;
  uint4* dst = vid_out + std::size_t(r) * dim_vec8;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int c = int(threadIdx.x); c < dim_vec8; c += blockDim.x) {
    l2::st16<l2::Evict::first>(dst + c, l2::ld_kv<l2::Evict::first>(src + c, pol), pol);
  }
}

__global__ void coalesce_txt_vec8_kernel(const uint4* __restrict__ out_win,
                                         const std::int32_t* __restrict__ txt_win_offsets, uint4* __restrict__ txt_out,
                                         int txt_rows, int num_windows, int dim_vec8) {
  const std::size_t total = std::size_t(txt_rows) * dim_vec8;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = int(idx / dim_vec8);
  const int c = int(idx - std::size_t(r) * dim_vec8);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int w = 0; w < num_windows; ++w) {
    const int src_row = txt_win_offsets[w] + r;
    float cur[8];
    kernels::unpack_bf16x8(out_win[std::size_t(src_row) * dim_vec8 + c], cur);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] += cur[j];
  }
  const float inv = 1.0f / float(num_windows);
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] *= inv;
  txt_out[idx] = kernels::pack_bf16x8(acc);
}

__global__ void scale_f32_kernel(float* __restrict__ data, std::size_t count, float scale) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) data[i] *= scale;
}

}

void patchify_33ch(const float* x_cthw, const float* cond_cthw, __nv_bfloat16* out_tokens, int t, int h, int w,
                   cudaStream_t stream) {
  TELA_CHECK(x_cthw && cond_cthw && out_tokens, "seedvr2::patchify_33ch: null pointer");
  TELA_CHECK(t > 0 && h > 0 && w > 0 && (h % 2) == 0 && (w % 2) == 0, "seedvr2::patchify_33ch: invalid dims");
  const std::size_t total = std::size_t(t) * (h >> 1) * (w >> 1) * k_vid_in_patch_cols;
  patchify_33ch_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x_cthw, cond_cthw, out_tokens, t, h, w);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_16ch(const __nv_bfloat16* in_tokens, float* out_cthw, int t, int h, int w, cudaStream_t stream) {
  TELA_CHECK(in_tokens && out_cthw, "seedvr2::unpatchify_16ch: null pointer");
  TELA_CHECK(t > 0 && h > 0 && w > 0 && (h % 2) == 0 && (w % 2) == 0, "seedvr2::unpatchify_16ch: invalid dims");
  const std::size_t total = std::size_t(k_latent_channels) * t * h * w;
  unpatchify_16ch_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(in_tokens, out_cthw, t, h, w);
  CUDA_CHECK(cudaGetLastError());
}

void stage_ada_single(const __nv_bfloat16* emb_6d, const __nv_bfloat16* attn_shift, const __nv_bfloat16* attn_scale,
                      const __nv_bfloat16* attn_gate, const __nv_bfloat16* mlp_shift, const __nv_bfloat16* mlp_scale,
                      const __nv_bfloat16* mlp_gate, float* out_6d, int dim, cudaStream_t stream) {
  TELA_CHECK(emb_6d && attn_shift && attn_scale && attn_gate && mlp_shift && mlp_scale && mlp_gate && out_6d && dim > 0,
           "seedvr2::stage_ada_single: invalid args");
  stage_ada_single_kernel<<<blocks_for(static_cast<std::size_t>(dim), k_threads), k_threads, 0, stream>>>(
      emb_6d, attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate, out_6d, dim);
  CUDA_CHECK(cudaGetLastError());
}

void stage_vid_out_ada(const __nv_bfloat16* emb_6d, const __nv_bfloat16* out_shift, const __nv_bfloat16* out_scale,
                       float* out_shift_f32, float* out_scale_f32, int dim, cudaStream_t stream) {
  TELA_CHECK(emb_6d && out_shift && out_scale && out_shift_f32 && out_scale_f32 && dim > 0,
           "seedvr2::stage_vid_out_ada: invalid args");
  stage_vid_out_ada_kernel<<<blocks_for(static_cast<std::size_t>(dim), k_threads), k_threads, 0, stream>>>(
      emb_6d, out_shift, out_scale, out_shift_f32, out_scale_f32, dim);
  CUDA_CHECK(cudaGetLastError());
}

void pack_window_qkv(const __nv_bfloat16* vid_qkv, const __nv_bfloat16* txt_qkv, const __nv_bfloat16* norm_q_vid,
                     const __nv_bfloat16* norm_k_vid, const __nv_bfloat16* norm_q_txt, const __nv_bfloat16* norm_k_txt,
                     const float* rope_freqs, const WindowRowMeta* row_meta, __nv_bfloat16* qkv_win, int total_rows,
                     int heads, int head_dim, int rope_freqs_per_axis, int txt_len, float eps, RopeKind rope_kind,
                     cudaStream_t stream) {
  TELA_CHECK(vid_qkv && txt_qkv && norm_q_vid && norm_k_vid && norm_q_txt && norm_k_txt && rope_freqs && row_meta &&
               qkv_win,
           "seedvr2::pack_window_qkv: null pointer");
  TELA_CHECK(head_dim == 128 && total_rows > 0 && heads > 0 && rope_freqs_per_axis > 0 && txt_len > 0,
           "seedvr2::pack_window_qkv: invalid dimensions (head_dim must be 128)");
  TELA_CHECK(kernels::is_aligned16(vid_qkv) && kernels::is_aligned16(txt_qkv) && kernels::is_aligned16(qkv_win) &&
               kernels::is_aligned16(norm_q_vid) && kernels::is_aligned16(norm_k_vid) &&
               kernels::is_aligned16(norm_q_txt) && kernels::is_aligned16(norm_k_txt),
           "seedvr2::pack_window_qkv: buffers must be 16-byte aligned");
  const unsigned grid = static_cast<unsigned>(total_rows);
  if (rope_kind == RopeKind::mm_lang_3d) {
    pack_window_qkv_hd128_kernel<RopeKind::mm_lang_3d><<<grid, k_pack_threads, 0, stream>>>(
        vid_qkv, txt_qkv, norm_q_vid, norm_k_vid, norm_q_txt, norm_k_txt, rope_freqs, row_meta, qkv_win, heads,
        rope_freqs_per_axis, txt_len, eps);
  } else {
    pack_window_qkv_hd128_kernel<RopeKind::pixel_3d><<<grid, k_pack_threads, 0, stream>>>(
        vid_qkv, txt_qkv, norm_q_vid, norm_k_vid, norm_q_txt, norm_k_txt, rope_freqs, row_meta, qkv_win, heads,
        rope_freqs_per_axis, txt_len, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void unpack_window_out(const __nv_bfloat16* out_win, const std::int32_t* vid_scatter_src,
                       const std::int32_t* txt_win_offsets, __nv_bfloat16* vid_out, __nv_bfloat16* txt_out,
                       int vid_rows, int txt_rows, int num_windows, int dim, cudaStream_t stream) {
  TELA_CHECK(out_win && vid_scatter_src && vid_out && vid_rows > 0 && num_windows > 0 && dim > 0 && (dim % 8) == 0,
           "seedvr2::unpack_window_out: invalid args");
  TELA_CHECK(kernels::is_aligned16(out_win) && kernels::is_aligned16(vid_out),
           "seedvr2::unpack_window_out: 16-byte alignment required");
  const int dim_vec8 = dim >> 3;
  unpack_vid_vec8_kernel<<<static_cast<unsigned>(vid_rows), k_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(out_win), vid_scatter_src, reinterpret_cast<uint4*>(vid_out), dim_vec8);
  CUDA_CHECK(cudaGetLastError());

  if (txt_out != nullptr && txt_rows > 0) {
    TELA_CHECK(txt_win_offsets && kernels::is_aligned16(txt_out), "seedvr2::unpack_window_out: invalid txt args");
    const std::size_t txt_total = std::size_t(txt_rows) * dim_vec8;
    coalesce_txt_vec8_kernel<<<blocks_for(txt_total, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(out_win), txt_win_offsets, reinterpret_cast<uint4*>(txt_out), txt_rows,
        num_windows, dim_vec8);
    CUDA_CHECK(cudaGetLastError());
  }
}

void fill_normal(float* out, std::size_t count, std::uint64_t seed, float scale, cudaStream_t stream) {
  if (count == 0) return;
  kernels::fill_normal_philox(out, count, seed, 0, stream);
  if (scale != 1.0f) {
    scale_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(out, count, scale);
    CUDA_CHECK(cudaGetLastError());
  }
}

}
