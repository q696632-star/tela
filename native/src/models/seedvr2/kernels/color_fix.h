#pragma once

#include "models/seedvr2/config.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace tela::models::seedvr2::color_fix {

std::size_t workspace_bytes(int h, int w, ColorFixKind kind);

void apply(const float* content_hwc, const float* style_hwc, float* out_hwc, void* workspace,
           std::size_t workspace_size_bytes, int h, int w, ColorFixKind kind, cudaStream_t stream);

}
