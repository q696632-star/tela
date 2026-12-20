#pragma once

#include "models/relayvsr/config.h"

#include <cuda_bf16.h>
#include <vector_types.h>

#include <utility>
#include <vector>

namespace tela::models::relayvsr {

std::vector<int> relay_keyframes(int frames, int interval = k_default_keyframe_interval);

std::pair<int, int> relay_latent_size(int height, int width, int latent_stride = 8);

int relay_chunk_size(int num_keyframes, int hp, int wp);

std::vector<__nv_bfloat16> sinusoidal_embedding_1d_bf16(int dim, float position);

std::vector<float> sinusoidal_embedding_1d_f32(int dim, float position);

std::vector<float2> build_dit_rope_3d(int frames, int hp, int wp);

std::vector<float2> build_flash_rope_3d(int t_val, int h_lat, int w_lat);

void transpose_conv2d_oihw_to_ohwi(const __nv_bfloat16* src, __nv_bfloat16* dst, int c_out, int c_in, int kh, int kw);

}
