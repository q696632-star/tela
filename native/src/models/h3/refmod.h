#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "models/h3/config.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {
struct RefModBuild;
struct RefModSummary;
}

namespace tela::refmod {

inline constexpr int k_max_bundle_members = 256;
inline constexpr int k_max_copies = 10;
inline constexpr int k_default_blur_factor = 8;
inline constexpr int k_default_sample_rate = 32000;
inline constexpr std::string_view k_meta_key = "refmod_meta";
inline constexpr std::string_view k_audio_meta_key = "audio_refmod_meta";

enum class Kind : std::uint8_t { image, video, audio };
enum class ComponentFilter : std::uint8_t { all, visual, audio };

enum class CurveDirection : std::uint8_t {
  constant,
  concept_at_start,
  concept_at_middle,
  concept_at_end,
  concept_at_ends,
};

enum class CurveShape : std::uint8_t {
  linear,
  ease,
  sigmoid,
  tanh,
  quadratic,
  cubic,
  exponential,
  stair,
  elastic,
  bump,
  dip,
};

struct CurveSpec {
  CurveDirection direction = CurveDirection::constant;
  CurveShape shape = CurveShape::linear;
  float value = 1.0f;
  bool active = false;
};

struct Item {
  Kind kind = Kind::image;
  int t = 1;
  int h = 0;
  int w = 0;
  int sample_rate = k_default_sample_rate;
  std::vector<float> latent;
  std::string name;
  std::string mode = "encode";
  std::string source;
  std::string source_shape;
  std::string pool;
  int optimize_steps = 0;
  std::vector<std::string> tags;
  std::string description;
  std::string concept_type = "generic";
  float retention = 1.0f;
  CurveSpec frame_curve;
  CurveSpec step_curve;

  int token_count() const noexcept;
};

struct Spec {
  std::filesystem::path path;
  float strength = 1.0f;
  int copies = 1;
  ComponentFilter filter = ComponentFilter::all;
};

std::string_view kind_name(Kind kind) noexcept;
std::string_view direction_name(CurveDirection direction) noexcept;
std::string_view shape_name(CurveShape shape) noexcept;

std::optional<float> parse_retention_preset(std::string_view text);
std::optional<CurveDirection> parse_curve_direction(std::string_view text);
std::optional<CurveShape> parse_curve_shape(std::string_view text);
std::optional<CurveSpec> parse_legacy_curve(std::string_view text);

double ease(CurveShape shape, double x);
float curve_value_at(const CurveSpec& spec, double x);
std::vector<float> curve_strengths(const CurveSpec& spec, int t);

std::vector<float> blur_visual(std::span<const float> latent, int t, int h, int w,
                               int factor = k_default_blur_factor);
std::vector<float> blur_audio(std::span<const float> latent, int t, int factor = k_default_blur_factor);

std::optional<std::vector<float>> weaken(const Item& item, float strength,
                                         const std::optional<CurveSpec>& curve_override = std::nullopt);
void apply_mask(Item& item, std::span<const std::uint8_t> rgb_mask, int mask_w, int mask_h,
                float bg_retention = 0.0f);

Spec parse_spec(std::string_view text);
std::filesystem::path resolve_path(std::string_view spec, std::span<const parse::ModelRoot> roots,
                                   bool emit_log = true);
std::filesystem::path resolve_path(std::string_view spec, const std::filesystem::path& explicit_models_dir = {},
                                   bool emit_log = true);
std::filesystem::path resolve_save_path(std::string_view out_spec, const std::filesystem::path& explicit_models_dir = {});

std::vector<Item> load(const std::filesystem::path& path, ComponentFilter filter = ComponentFilter::all);
void save(const std::filesystem::path& path, std::span<const Item> items, std::string_view bundle_name = {},
          Dtype store_dtype = Dtype::f32);
engine::RefModSummary build_bundle(const engine::RefModBuild& req);

}
