#pragma once

#include "kernels/attn/attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::attn {

inline constexpr int k_head_dim = 128;
inline constexpr int head_dim = k_head_dim;
inline constexpr int k_spark_min_sparse_rows = 17 * tile;
inline constexpr int k_spark_max_tiles = 65535;
inline constexpr int k_spark_max_rows = k_spark_max_tiles * tile;

enum class Input : std::uint8_t {
  qkv,
  normed,
  centred,
};

struct Source {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long row_stride = 0, head_stride = 0;
  Input input = Input::qkv;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0;
  int queries = 0;
  bool reuse_tail = false;
  long long kv_row_stride = 0;
};

struct DenseOperands {
  std::int8_t* k = nullptr;

  float2* k_scale = nullptr;

  void* v = nullptr;

  float* k_sum = nullptr;
  float* k_mean = nullptr;
  float* v_peak = nullptr;

  float* v_scale = nullptr;
  std::int8_t* q = nullptr;
  float* q_scale = nullptr;
  float* k_tile_s2 = nullptr;
  std::uint32_t* v_sf = nullptr;
  float* v_mean = nullptr;
  std::uint32_t* q_sf = nullptr;
};

enum class Fp4PvMode : std::uint8_t {
  fp8,
  fp4,
};

inline constexpr Fp4PvMode k_default_fp4_pv_mode = Fp4PvMode::fp4;

struct Shape {
  int warps = 4, stages = 2;
};

// 上游的「张量视图」：packed qkv（需要 norm/rope）或分离的 q/k/v（已经 norm+rope 过）。
//
// 这里放成 inline：`sol/attend_sol.cu` 在 arch 70 的独立目标里，不能依赖
// attn.cu 的符号（否则 arch 70 的测试目标链接不上）。
inline Source source(const Args& args, int queries) {
  const long long width = 1LL * args.heads * head_dim;
  if (args.q != nullptr) {
    const long long q_stride = args.q_row_stride > 0 ? args.q_row_stride : width;
    const long long kv_stride = args.kv_row_stride > 0 ? args.kv_row_stride : width;
    return {.q = args.q, .k = args.k, .v = args.v, .row_stride = q_stride, .head_stride = head_dim,
            .input = Input::normed, .q_norm = nullptr, .k_norm = nullptr, .rope = nullptr, .eps = 0.f,
            .queries = queries, .reuse_tail = false, .kv_row_stride = kv_stride};
  }
  return {.q = args.qkv, .k = args.qkv + width, .v = args.qkv + 2 * width, .row_stride = 3 * width,
          .head_stride = head_dim, .input = Input::qkv, .q_norm = args.q_norm, .k_norm = args.k_norm,
          .rope = args.rope, .eps = args.eps, .queries = queries, .reuse_tail = false, .kv_row_stride = 3 * width};
}

// sm_70 (Volta) fp16 后端（PR3）：`attend()` 的 Path::mma_f16 分支入口。
// 实现在 src/kernels/attn/sol/attend_sol.cu（arch 70 专用目标）。
// 没有 sm_70 后端的构建由 src/kernels/attn/sol/sol_stub.cpp 提供抛错版本。
namespace sol {
void attend_sol(const Args& args, const Plan& plan, cudaStream_t stream);
}

Shape pick_shape(Path path, const Device& device);
std::size_t dense_bytes(Path path, int rows, int heads);
DenseOperands carve_dense(Path path, void* workspace, int rows, int heads);
void prepare_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                   cudaStream_t stream);
void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads = 0, int kv_rows = 0);

void prepare_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                            Fp4PvMode pv_mode, cudaStream_t stream);
void run_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                        Shape shape, Fp4PvMode pv_mode, __nv_bfloat16* out, cudaStream_t stream, int out_heads = 0,
                        int kv_rows = 0);
void repack_dense_int8_to_fp4_120a(const DenseOperands& ops, int rows, int heads, cudaStream_t stream);
Shape pick_fp4_shape_120a(const Device& device, Fp4PvMode pv_mode);

struct SparkArgs {
  int rows = 0, heads = 0;
  int video_tokens = 0;
  float topk = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
};

std::size_t spark_bytes(int rows, int heads);
namespace spark {
void attend(const Source& src, const SparkArgs& a, void* workspace, __nv_bfloat16* out, cudaStream_t stream);
}

}
