#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::linear::nvfp4 {

std::size_t weight_bytes(int rows, int cols, bool has_smooth, int rank);
Weight place_weight(void* memory, int rows, int cols, int hadamard, bool has_smooth, int rank);
std::size_t coded_bytes(Input input, int rows, int cols, Path path, int rank);

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
               cudaStream_t stream, Path path = Path::base);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* norm_out, cudaStream_t stream, Path path = Path::base);

void project_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t,
                       cudaStream_t stream);
void fold_smooth_lora_down(const __nv_bfloat16* lora_down_raw, const __nv_bfloat16* smooth_scale,
                           __nv_bfloat16* lora_down_eff, int rank, int cols, cudaStream_t stream);
void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream,
                      __nv_bfloat16* lora_down_raw_out);

namespace detail {

enum class EpilogueKind : std::uint8_t { plain, gate, dual_swiglu };

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
  const std::int32_t* row_mod;
};

inline bool is_aligned_16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path = Path::base, const SwiGLUBranch* branches = nullptr,
                      int branch_count = 0);

void launch_quantize_120a(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, const Coded& out,
                          __nv_bfloat16* swiglu_buf, cudaStream_t stream, Path path);

void launch_quantize_norm_120a(const NormArgs& args, bool has_res, __nv_bfloat16* x, int begin, int rows, int cols,
                               const Weight& w, const Coded& out, __nv_bfloat16* norm_out, cudaStream_t stream,
                               Path path);

}

}
