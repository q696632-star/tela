#pragma once

#include "kernels/linear/linear.h"

#include <array>
#include <string>

namespace tela::models::relayvsr {

inline constexpr int k_default_keyframe_interval = 15;
inline constexpr int k_wan_context_frames = 4;
inline constexpr int k_wan_win_h = 22;
inline constexpr int k_wan_win_w = 40;
inline constexpr int k_wan_chunk_tokens = 32768;
inline constexpr int k_wan_cache_keyframes = 7;
inline constexpr int k_flash_cond_win = 48;
inline constexpr int k_flash_vid_win = 24;

inline constexpr int k_dit_dim = 3072;
inline constexpr int k_dit_heads = 24;
inline constexpr int k_dit_head_dim = 128;
inline constexpr int k_dit_ffn_dim = 14336;
inline constexpr int k_dit_depth = 30;
inline constexpr int k_dit_latent_channels = 48;
inline constexpr int k_dit_freq_dim = 256;
inline constexpr int k_dit_text_len = 512;
inline constexpr int k_dit_text_dim = 4096;
inline constexpr int k_dit_lq_hidden1 = 768;
inline constexpr int k_dit_lq_hidden2 = 3072;
inline constexpr int k_dit_patch_out_cols = 4 * k_dit_latent_channels;
inline constexpr float k_dit_norm_eps = 1e-6f;
inline constexpr float k_flow_timestep = 1000.0f;

inline constexpr int k_flash_dim = 512;
inline constexpr int k_flash_depth = 10;
inline constexpr int k_flash_num_heads = 8;
inline constexpr int k_flash_kv_groups = 2;
inline constexpr int k_flash_head_dim = 64;
inline constexpr int k_flash_hidden_dim = 1408;
inline constexpr int k_flash_spatial_head_dim = 1024;
inline constexpr int k_flash_residual_channels = 768;
inline constexpr int k_flash_pixel_shuffle = 16;
inline constexpr float k_flash_norm_eps = 1e-5f;

inline constexpr double k_rope_theta = 10000.0;
inline constexpr std::array<int, 3> k_dit_rope_axes = {44, 42, 42};
inline constexpr std::array<int, 3> k_flash_rope_axes = {16, 24, 24};

struct ArchConfig {
  std::string prefix;
  int upscale_factor = 2;
  int latent_stride = 8;
  int dim = k_dit_dim;
  int heads = k_dit_heads;
  int head_dim = k_dit_head_dim;
  int ffn_dim = k_dit_ffn_dim;
  int depth = k_dit_depth;
  int in_channels = k_dit_latent_channels;
  int out_channels = k_dit_latent_channels;
  int freq_dim = k_dit_freq_dim;
  int text_len = k_dit_text_len;
  int text_dim = k_dit_text_dim;
  int lq_hidden1 = k_dit_lq_hidden1;
  int lq_hidden2 = k_dit_lq_hidden2;
  linear::Format weight_format = linear::Format::int8;

  bool operator==(const ArchConfig&) const = default;
};

struct FlashConfig {
  int upscale_factor = 2;
  int latent_stride = 8;
  int latent_channels = k_dit_latent_channels;
  int dim = k_flash_dim;
  int depth = k_flash_depth;
  int num_heads = k_flash_num_heads;
  int kv_groups = k_flash_kv_groups;
  int head_dim = k_flash_head_dim;
  int hidden_dim = k_flash_hidden_dim;
  int spatial_head_dim = k_flash_spatial_head_dim;
  int cond_win_h = k_flash_cond_win;
  int cond_win_w = k_flash_cond_win;
  int vid_win_h = k_flash_vid_win;
  int vid_win_w = k_flash_vid_win;
  float eps = k_flash_norm_eps;

  bool operator==(const FlashConfig&) const = default;
};

}
