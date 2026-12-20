#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::linear::w4a8_signmag {

struct Weight {
  const std::uint8_t* packed = nullptr;
  const std::uint8_t* group_scale = nullptr;
  const float* channel_scale = nullptr;
  const float* inv_smooth = nullptr;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
};

std::size_t workspace_bytes(std::size_t rows, int cols, int padded_cols, int num_ranks, bool row_sharded) noexcept;
std::size_t workspace_bytes(int m, const Weight& w) noexcept;

void multiply(const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y, void* workspace, cudaStream_t stream);

}
