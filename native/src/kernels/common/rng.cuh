#pragma once

#include <cstdint>

namespace tela::kernels {

__host__ __device__ __forceinline__ std::uint32_t pcg32(std::uint64_t key) noexcept {
  const std::uint32_t state = static_cast<std::uint32_t>(key ^ (key >> 32)) * 747796405u + 2891336453u;
  const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

}
