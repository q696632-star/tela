#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::attn {

struct Domain {
  const std::int32_t* rows = nullptr;
  const std::int32_t* samples = nullptr;
  int video_tokens = 0, heads = 0;
};

std::vector<std::int32_t> hilbert_samples(std::array<int, 3> grid);

std::size_t reblock_bytes(int video_tokens, int heads);

void fit_factor(const Source& src, const Domain& domain, __nv_bfloat16* factor, cudaStream_t stream);

void reblock(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch,
             std::int32_t* query_permutation, std::int32_t* key_permutation, cudaStream_t stream);

void reblock_chunked(const __nv_bfloat16* q_samples, const std::int8_t* k_int8, const float* k_scale,
                     const Domain& domain, void* scratch, std::int32_t* key_permutation, cudaStream_t stream);

}
