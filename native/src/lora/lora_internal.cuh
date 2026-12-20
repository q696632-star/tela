#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace tela {
class Safetensors;
}

namespace tela::lora::detail {

inline constexpr std::size_t k_align = 256;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               cudaStream_t stream, bool trans_w = true);
std::optional<double> metadata_alpha(const Safetensors& map, const std::filesystem::path& path);
double read_alpha_checked(const Safetensors& map, const std::filesystem::path& path, std::string_view name);

}
