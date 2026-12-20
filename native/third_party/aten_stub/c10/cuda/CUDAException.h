// ============================================================
// c10 最小桩：flash-attn 的 launch template 只用两个宏。
//   C10_CUDA_CHECK(expr)          —— 检查 cudaError_t
//   C10_CUDA_KERNEL_LAUNCH_CHECK() —— 检查上一次 kernel 启动
//
// 语义与 c10 一致：出错时打印并 abort。
// ============================================================
#pragma once

#include <c10/util/Exception.h>

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#ifndef C10_CUDA_CHECK
#define C10_CUDA_CHECK(expr)                                                       \
  do {                                                                              \
    cudaError_t _status = (expr);                                                  \
    if (_status != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(_status));        \
      std::abort();                                                                 \
    }                                                                               \
  } while (0)
#endif

#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
#endif
