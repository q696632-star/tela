#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/common/horizon_basis.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace tela::model {

enum class HeadKind : std::uint8_t { plain, pdd, horizon_basis };

struct PddConfig { int steps = 1, audio_steps = 1; std::vector<float> sigmas; };
struct PddSpan { int start = 0, stop = 1; };
struct PddBlend { int start = 0, count = 1; std::array<float, 64> weights{1.f}; };
struct HeadView { const __nv_bfloat16* weight = nullptr; const float* bias = nullptr; };
struct HeadScratch { __nv_bfloat16* dyn_w = nullptr; float* dyn_b = nullptr; void* scratch = nullptr; std::size_t scratch_bytes = 0; };
struct StepInterval { float sigma = 0.f, sigma_next = 0.f, shift_from = 0.f, shift_to = 0.f; };
struct BasisSource { const Safetensors* file = nullptr; std::filesystem::path path; float strength = 1.f; };

struct StepHead {
  HeadKind kind = HeadKind::plain;
  const __nv_bfloat16 *video_w = nullptr, *audio_w = nullptr;
  const float *video_b = nullptr, *audio_b = nullptr;
  const __nv_bfloat16 *base_video_w = nullptr, *base_audio_w = nullptr;
  const float *base_video_b = nullptr, *base_audio_b = nullptr;
  int pdd_steps = 1, pdd_audio_steps = 1;
  std::vector<float> pdd_sigmas;
  basis::Kind basis_kind = basis::Kind::triangular;
  basis::Factors video_basis{}, audio_basis{};
  bool basis_in_main_heap = false;
  float default_final_step_scale = 0.5f;
  int default_steps = 4;

  bool has_output_head() const noexcept { return video_w != nullptr; }
  bool is_dynamic() const noexcept { return has_output_head() && kind != HeadKind::plain; }
  std::size_t dyn_weight_elems() const noexcept;
  std::size_t dyn_bias_elems() const noexcept;
  std::size_t scratch_bytes() const noexcept;
};

std::array<basis::StreamSpec, 2> basis_streams(bool require_audio) noexcept;
PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows = 0,
                           std::int64_t audio_out_rows = 0);
std::vector<float> pdd_grid(int pdd_steps, float flow_shift);
PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next);
PddBlend plan_pdd_blend(std::span<const float> pdd_sigmas, int pdd_steps, float cur_v, float next_v,
                        float shift_from = 0.f, float shift_to = 0.f);
PddConfig probe_checkpoint_pdd(const Safetensors& ckpt, bool& has_audio);
void validate_head_compat(const Safetensors& ckpt, const std::filesystem::path& checkpoint,
                          std::span<const lora::File> eff_loras, const std::filesystem::path& dwd_adapter,
                          const std::filesystem::path& overlay);
void validate_head_compat(const std::filesystem::path& checkpoint, std::span<const lora::File> eff_loras,
                          const std::filesystem::path& dwd_adapter, const std::filesystem::path& overlay);
std::optional<BasisSource> find_basis_source(const lora::Stack& stack, std::optional<lora::Apply> filter,
                                             bool require_audio);
std::optional<BasisSource> resolve_folded_basis(const Safetensors& ckpt, const std::filesystem::path& ckpt_path,
                                                const lora::Stack& stack, int pdd_steps, bool has_audio);
std::optional<BasisSource> resolve_branch_basis(const lora::Stack& stack, const StepHead& head, bool has_audio);
void load_basis_head(const BasisSource& src, Heap& dst_heap, bool has_audio, StepHead& head, bool in_main_heap,
                     cudaStream_t stream, PinnedUploader* uploader = nullptr);
HeadView select_head(const StepHead& head, bool is_audio, const StepInterval& iv, const HeadScratch& scratch,
                     cudaStream_t stream);

}
