#pragma once

#include "kernels/linear/linear.h"

#include <cstdint>
#include <string>

namespace tela::models::seedvr2 {

inline constexpr float k_vae_scale = 0.9152f;
inline constexpr int k_latent_channels = 16;
inline constexpr int k_vid_in_channels = 33;
inline constexpr int k_vid_in_patch_cols = 132;
inline constexpr int k_vid_out_patch_rows = 64;
inline constexpr int k_txt_in_dim = 5120;
inline constexpr int k_sinusoidal_dim = 256;
inline constexpr float k_norm_eps = 1e-5f;
inline constexpr float k_vae_norm_eps = 1e-6f;
inline constexpr int k_vae_groups = 32;
inline constexpr int k_720p_ref_area = 45 * 80;
inline constexpr int k_max_temporal_window = 30;
inline constexpr int k_win_nt = 4;
inline constexpr int k_win_nh = 3;
inline constexpr int k_win_nw = 3;
inline constexpr int k_dim_7b = 3072;

enum class MlpKind : std::uint8_t { swiglu, gelu_tanh };
enum class RopeKind : std::uint8_t { mm_lang_3d, pixel_3d };
enum class ColorFixKind : std::uint8_t { lab, wavelet, adain, off };

struct ArchConfig {
  std::string prefix;
  int depth = 0;
  int dim = 0;
  int heads = 0;
  int head_dim = 0;
  int mm_layers = 0;
  int mlp_hidden = 0;
  int rope_freqs_per_axis = 0;
  int rot_dim = 0;
  int pos_txt_len = 0;
  int neg_txt_len = 0;
  MlpKind mlp_kind = MlpKind::swiglu;
  RopeKind rope_kind = RopeKind::mm_lang_3d;
  linear::Format weight_format = linear::Format::bf16;
  bool has_vid_out_norm = false;
  bool is_last_layer_vid_only = false;

  bool operator==(const ArchConfig&) const = default;
};

}
