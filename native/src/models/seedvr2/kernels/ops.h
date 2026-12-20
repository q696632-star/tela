#pragma once

#include "models/seedvr2/config.h"
#include "models/seedvr2/window.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::seedvr2::ops {

void patchify_33ch(const float* x_cthw, const float* cond_cthw, __nv_bfloat16* out_tokens, int t, int h, int w,
                   cudaStream_t stream);

void unpatchify_16ch(const __nv_bfloat16* in_tokens, float* out_cthw, int t, int h, int w, cudaStream_t stream);

void stage_ada_single(const __nv_bfloat16* emb_6d, const __nv_bfloat16* attn_shift, const __nv_bfloat16* attn_scale,
                      const __nv_bfloat16* attn_gate, const __nv_bfloat16* mlp_shift, const __nv_bfloat16* mlp_scale,
                      const __nv_bfloat16* mlp_gate, float* out_6d, int dim, cudaStream_t stream);

void stage_vid_out_ada(const __nv_bfloat16* emb_6d, const __nv_bfloat16* out_shift, const __nv_bfloat16* out_scale,
                       float* out_shift_f32, float* out_scale_f32, int dim, cudaStream_t stream);

void pack_window_qkv(const __nv_bfloat16* vid_qkv, const __nv_bfloat16* txt_qkv, const __nv_bfloat16* norm_q_vid,
                     const __nv_bfloat16* norm_k_vid, const __nv_bfloat16* norm_q_txt, const __nv_bfloat16* norm_k_txt,
                     const float* rope_freqs, const WindowRowMeta* row_meta, __nv_bfloat16* qkv_win, int total_rows,
                     int heads, int head_dim, int rope_freqs_per_axis, int txt_len, float eps, RopeKind rope_kind,
                     cudaStream_t stream);

void unpack_window_out(const __nv_bfloat16* out_win, const std::int32_t* vid_scatter_src,
                       const std::int32_t* txt_win_offsets, __nv_bfloat16* vid_out, __nv_bfloat16* txt_out,
                       int vid_rows, int txt_rows, int num_windows, int dim, cudaStream_t stream);

void fill_normal(float* out, std::size_t count, std::uint64_t seed, float scale, cudaStream_t stream);

}
