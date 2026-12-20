#pragma once

#include "kernels/attn/spark/reblock.h"

#include <cstddef>
#include <cstdint>

namespace tela::attn::detail {

std::size_t factor_smem_bytes() noexcept;
std::size_t project_smem_bytes() noexcept;

void launch_factor_samples(const __nv_bfloat16* q_samples, const Domain& domain, __nv_bfloat16* factor,
                           cudaStream_t stream);

void launch_project(bool chunked, const Source& src, const std::int8_t* k_int8, const float* k_scale,
                    const Domain& domain, const __nv_bfloat16* factor, __nv_bfloat16* kp, float* norms,
                    cudaStream_t stream);

}
