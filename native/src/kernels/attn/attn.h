#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace tela::attn {

inline constexpr int tile = 64;

enum class Path : std::uint8_t {
  mma_int8_f16,
  mma_fp8,
  mma_int8,
  mma_fp4,
  // sm_70 (Volta / V100) fp16 后端：K/V 全 fp16，不量化。
  // Volta 没有 int8 / fp8 tensor core，也没有 ldmatrix（sm_75+），
  // 所以上游的 int8/fp8 dense / spark 内核在 V100 上跑不了。
  // 实现在 src/kernels/attn/sol/attend_sol.cu（arch 70 专用目标）。
  mma_f16,
};
inline constexpr std::pair<std::string_view, Path> path_names[] = {
    {"mma_int8_f16", Path::mma_int8_f16},
    {"mma_fp8", Path::mma_fp8},
    {"mma_int8", Path::mma_int8},
    {"mma_fp4", Path::mma_fp4},
    {"mma_f16", Path::mma_f16}};

enum class Keys : std::uint8_t {
  all,
  routed,
  listed,
};

enum class Reuse : std::uint8_t {
  none,
  store,
  load,
};

struct Rows {
  int active_rows = 0;
  Reuse reuse = Reuse::none;
};

struct Plan {
  Keys keys = Keys::all;
  const std::int32_t* order = nullptr;
  const std::int32_t* inverse = nullptr;
  int sparse_rows = 0;
  float topk = 0, tau = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
  std::int32_t* tile_offsets = nullptr;
  std::int32_t* tile_keys = nullptr;
  Rows rows;
};

struct Device {
  int sms = 0;
  std::size_t smem_per_sm = 0;
  std::size_t l2 = 0;
};

struct Args {
  const __nv_bfloat16* qkv = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0;
  int rows = 0, heads = 0;
  Device device;
  Path path;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  __nv_bfloat16* out = nullptr;
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long q_row_stride = 0, kv_row_stride = 0;
  int kv_rows = 0;
};

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows = 0);

void attend(const Args& args, const Plan& plan, cudaStream_t stream);

}
