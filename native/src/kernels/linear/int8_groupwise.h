#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::linear::int8_groupwise {

struct Weight {
  const std::int8_t* codes = nullptr;
  const float* scale = nullptr;
  int rows = 0;
  int cols = 0;
  int group_size = 64;
};

struct Coded {
  const std::int8_t* codes = nullptr;
  const float* scale = nullptr;
  int rows = 0;
  int cols = 0;
  int group_size = 64;
};

static_assert(std::is_trivially_copyable_v<Weight>);
static_assert(std::is_trivially_copyable_v<Coded>);

std::size_t coded_bytes(int rows, int cols, int group_size);

Coded quantize(const __nv_bfloat16* x, int rows, int cols, int group_size, void* mem, cudaStream_t stream);

Coded swiglu_quantize_g64(const __nv_bfloat16* gate_up, int rows, int hidden, void* mem, cudaStream_t stream);

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

}  // namespace tela::linear::int8_groupwise
