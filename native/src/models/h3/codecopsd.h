#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace tela::engine {

enum class RefTokensMode : std::uint8_t {
  full,
  codec,
  pcrg,
};

struct CodecOpsdSettings {
  RefTokensMode mode = RefTokensMode::full;
  bool is_enabled = false;
  bool is_vlm_drop = true;
  std::optional<float> video_drop;
  float pcrg_sigma = 0.40f;
  std::filesystem::path ref_mask;
  std::filesystem::path lora;
  float lora_strength = 1.f;
};

struct Gaze {
  std::vector<std::uint8_t> keep;
  std::vector<std::uint8_t> vlm_keep;
  int t_tok = 0, h_tok = 0, w_tok = 0;

  int kept_count() const;
  int total_count() const { return t_tok * h_tok * w_tok; }
};

enum class PcrgTier : std::uint8_t { prune = 0, cache = 1, keep = 2 };

struct PcrgAssignment {
  std::vector<PcrgTier> tiers;
  std::vector<std::uint8_t> keep_mask;
  std::vector<std::uint8_t> cache_mask;
  int keep_count = 0, cache_count = 0, prune_count = 0;
};

std::vector<int> frame_groups(int num_frames);

std::vector<int> sampled_frames(int num_frames, double fps = 24.0, double sample_fps = 2.0);

bool has_codec_gazer();

Gaze codec_gaze(const std::uint8_t* rgb, int t, int h, int w, std::optional<float> video_drop, bool want_vlm = true,
                const std::filesystem::path& ffmpeg_path = {});

std::vector<std::uint8_t> or_resize(std::span<const std::uint8_t> keep, int h_in, int w_in, int h_out, int w_out);

std::vector<std::uint8_t> sheet_vlm_keep(const Gaze& sheet_gaze, int mh, int mw);

std::vector<std::uint8_t> guide_vlm_keep(const Gaze& guide_gaze, int guide_frames, int mh, int mw, int blocks,
                                         double fps = 24.0, double sample_fps = 2.0);

std::vector<float> pcrg_redundancy_scores(std::span<const float> latent, int t, int lh, int lw);

std::vector<std::uint8_t> pcrg_block_rank(std::span<const float> r_map, int ph, int pw, float rho = 0.70f);

PcrgAssignment pcrg_assign(std::span<const float> r_map, std::span<const float> g_map, int ph, int pw,
                           float rho = 0.70f, float sigma = 0.40f);

std::vector<std::uint8_t> ref_mask_from_rgb(const std::uint8_t* rgb, int t, int h, int w, int target_t, int target_h,
                                            int target_w, int guide_frames = 0);

std::vector<std::uint8_t> load_ref_mask(const std::filesystem::path& path, int target_t, int target_h, int target_w,
                                        int guide_frames);

}
