#pragma once

#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::basis {

enum class Kind : std::uint8_t { triangular };

struct Factors {
  const __nv_bfloat16 *a = nullptr, *b = nullptr;
  int basis_count = 0, out_dim = 0, in_dim = 0, rank = 0;
  float scale = 1.f;
};

struct StreamSpec {
  std::string_view stem;
  int out_dim = 0, in_dim = 0;
  bool required = true;
};

struct Meta {
  Kind kind = Kind::triangular;
  float final_step_scale = 0.5f;
  int default_steps = 4;
};

struct ExportData {
  std::vector<TensorSpec> specs;
  std::vector<std::vector<std::byte>> payloads;
  std::vector<std::pair<std::string, std::string>> metadata;
};

float coeffs(Kind kind, float sigma, float sigma_next, float shift_from, std::span<float> out, float shift_to = 0.f);
std::size_t scratch_bytes(int out_dim, int rank, int basis_count) noexcept;
void materialize(const __nv_bfloat16* base_w, const Factors& factors, std::span<const float> c, float base_scale,
                 __nv_bfloat16* out_w, void* scratch, std::size_t scratch_bytes, cudaStream_t stream);
Meta parse_meta(const Safetensors& st, const std::filesystem::path& path);
bool has_any_stream(const Safetensors& st, std::span<const StreamSpec> specs) noexcept;
void validate_streams(const Safetensors& st, const std::filesystem::path& path, std::span<const StreamSpec> specs,
                      float strength);
std::size_t factor_bytes(const Safetensors& st, std::span<const StreamSpec> specs);
std::vector<Factors> load_factors(const Safetensors& st, const std::filesystem::path& path,
                                  std::span<const StreamSpec> specs, float strength, void* dev_mem,
                                  cudaStream_t stream, PinnedUploader* uploader = nullptr);
ExportData prepare_export(const Safetensors& st, const std::filesystem::path& path, std::span<const StreamSpec> specs,
                          float strength, std::string_view dst_root = "");

}
