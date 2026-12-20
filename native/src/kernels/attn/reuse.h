#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::attn {

void extract_reuse_kv(const Source& src, int active_rows, int rows, int heads, __nv_bfloat16* reuse_kv,
                      cudaStream_t stream);

void fill_reuse_qkv(const Source& src, int active_rows, int rows, int heads, const __nv_bfloat16* reuse_kv,
                    __nv_bfloat16* qkv, cudaStream_t stream);

void compact_query_permutation(const std::int32_t* key_permutation, const std::int32_t* order, int rows,
                               int sparse_rows, int heads, int active_rows, std::int32_t* query_permutation,
                               cudaStream_t stream);

}
