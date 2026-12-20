// ============================================================
// ATen/cuda/CUDAGeneratorImpl.h 最小桩
//
// flash-attn 的 flash.h 只用到 at::PhiloxCudaState（作为 Flash_fwd_params 的成员）。
// at::cuda::philox::unpack 定义在 ATen/cuda/detail/UnpackRaw.cuh（那边 include 本文件）。
// ============================================================
#pragma once

#include <cstdint>

namespace at {

// flash.h 里 `at::PhiloxCudaState philox_args;` 只要是个可默认构造的类型。
struct PhiloxCudaState {
  uint64_t seed = 0;
  uint64_t offset = 0;
};

}  // namespace at
