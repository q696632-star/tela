// sm_70 (Volta / V100) fp16 attention —— **上游接线**（PR3）。
//
// `tela::attn::attend()` 在 `Path::mma_f16` 时分派到这里（本文件是那个分支的实现）。
//
// 语义：K/V 全 fp16，不量化。Volta（sm_70）没有 int8 / fp8 tensor core，
// 也没有 ldmatrix（sm_75+），所以上游的 int8/fp8 dense / spark 内核在 V100 上
// 根本编不出来（ldmatrix 要求 sm_75）。FA2 的 sm_70 稀疏内核是 V100 上唯一
// 可用的 fp16 flash-attention。
//
// 数据流：
//
//   上游 bf16 q/k/v ──prep_sol──▶ fp16 staging [rows][heads][128]
//        │  · q / k 走上游 rows.cuh 的 apply_norm_rope（**不重写 RoPE**，R5）
//        │  · v 原样（上游也不对 v 做 norm/rope）
//        │  · 行置换：attention 行 r 读 engine 行 e = order[h*rows + r]
//        ▼
//   staging ──route_sol──▶ CSR
//        │  · Keys::all    → 全选 CSR（等价 dense）
//        │  · Keys::routed → 阈值 CSR（Sol-Attn 语义，见 R7 的语义差异说明）
//        ▼
//   staging ──FA2 sm70──▶ fp16 输出
//        ▼
//   fp16 输出 ──convert_sol──▶ 上游 bf16 out（按 order 行置换，只写活跃行）
//
// 与上游 dense 的对应关系：
//   * 「attention 行 r ↔ engine 行 e = order[r]」：上游 dense.cu 加载 q/k/v 与
//     store_dense_output 写回都是这个约定（ptx.cuh:239-266）。
//   * 上游只写 engine 行号 < queries（活跃行）的输出：这里同样跳过。
//   * softmax 缩放 = 1/sqrt(128)：上游 dense.cu:19 的 scale_log2 同源。
//
// **明确不支持**（抛错，绝不静默回退到别的路径）：
//   * kv_rows != rows（R14）
//   * Plan.keys == Keys::listed（上游自己也没实现）
//   * Reuse::load / Reuse::store（R9：第一阶段禁用 KV 复用）
//   * chunked qkv 路径（R8：在 chunked.cu 的 dispatch_dense_path 里拦截）

#include "kernels/attn/sol/sol.h"

#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::attn::sol {
namespace {

constexpr int kPrepWarps = 4;
constexpr int kPrepThreads = kPrepWarps * 32;

__device__ __forceinline__ uint2 pack_half4(const float (&x)[4]) {
  const __half2 lo = __floats2half2_rn(x[0], x[1]);
  const __half2 hi = __floats2half2_rn(x[2], x[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// bf16 → fp16 staging。
//
// 行序：attention 行 r 读 engine 行 e = order[h*rows + r]（与上游 dense.cu 一致）。
// q / k 走上游的 apply_norm_rope（rows.cuh:71-103），**不重写 RoPE**（R5）。
// v 原样拷贝（上游 prepare.cu 的 load_v 也不对 v 做 norm/rope）。
__global__ void prep_sol_kernel(const Source src, const std::int32_t* order, int rows, int heads,
                                __half* q_stage, __half* k_stage, __half* v_stage) {
  const int h = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.y * kPrepWarps + (threadIdx.x >> 5);
  if (r >= rows) return;
  const int e = order ? order[std::size_t(h) * rows + r] : r;
  const long long q_off = e * src.row_stride + h * src.head_stride + 4 * lane;
  const long long kv_off = e * kv_stride_of(src) + h * src.head_stride + 4 * lane;
  const std::size_t dst_off = (std::size_t(r) * heads + h) * kHeadDim + 4 * lane;

  // apply_norm_rope 的 norm 指针要已经偏移到 head h。norm 缓冲是 [heads][128]
  // （跨行共享，不是 per-row），所以偏移就是 h * head_stride。
  const long long q_norm_off = src.q_norm ? h * src.head_stride : 0;
  const long long k_norm_off = src.k_norm ? h * src.head_stride : 0;

  float x[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.q + q_off), x);
  if (src.input == Input::qkv) apply_norm_rope(x, src.q_norm + q_norm_off, src.rope, src.eps, e, lane);
  *reinterpret_cast<uint2*>(q_stage + dst_off) = pack_half4(x);

  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.k + kv_off), x);
  if (src.input == Input::qkv) apply_norm_rope(x, src.k_norm + k_norm_off, src.rope, src.eps, e, lane);
  *reinterpret_cast<uint2*>(k_stage + dst_off) = pack_half4(x);

  float v[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + kv_off), v);
  *reinterpret_cast<uint2*>(v_stage + dst_off) = pack_half4(v);
}

}  // namespace

void attend_sol(const tela::attn::Args& args, const tela::attn::Plan& plan, cudaStream_t stream) {
  using tela::attn::Keys;
  using tela::attn::Path;
  using tela::attn::Reuse;

  if (args.path != Path::mma_f16)
    throw std::runtime_error("attend_sol: the sm_70 fp16 backend only serves Path::mma_f16");
  if (args.rows <= 0 || args.heads <= 0)
    throw std::runtime_error("attend_sol: rows and heads must be positive");
  if (args.workspace == nullptr || args.out == nullptr)
    throw std::runtime_error("attend_sol: workspace and out must be non-null");
  if (plan.rows.active_rows <= 0 || plan.rows.active_rows > args.rows)
    throw std::runtime_error("attend_sol: active_rows outside [1, rows]");
  if (plan.keys == Keys::listed)
    throw std::runtime_error("attend_sol: listed key tiles are not implemented");
  if (plan.rows.reuse != Reuse::none)
    throw std::runtime_error("attend_sol: KV reuse is not supported by the sm_70 fp16 backend");

  const int kv = args.kv_rows > 0 ? args.kv_rows : args.rows;
  if (kv != args.rows)
    throw std::runtime_error("attend_sol: kv_rows != rows is not supported by the sm_70 fp16 backend");

  const bool separate = (args.q != nullptr || args.k != nullptr || args.v != nullptr);
  if (separate) {
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr)
      throw std::runtime_error("attend_sol: separate q, k, v pointers must all be non-null");
  } else if (args.qkv == nullptr) {
    throw std::runtime_error("attend_sol: qkv pointer must be non-null");
  }

  const std::size_t need = sizes::total_bytes(args.rows, kv, args.heads);
  if (args.workspace_bytes < need)
    throw std::runtime_error("attend_sol: workspace smaller than the sm_70 fp16 workspace (" +
                             std::to_string(args.workspace_bytes) + " < " + std::to_string(need) + ")");

  const long long width = 1LL * args.heads * kHeadDim;
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * kHeadDim * sizeof(__nv_bfloat16);
  const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * kHeadDim * sizeof(__nv_bfloat16);
  if (separate) {
    const std::size_t q_bytes = std::size_t(args.rows) * width * sizeof(__nv_bfloat16);
    const std::size_t kv_bytes = std::size_t(kv) * width * sizeof(__nv_bfloat16);
    if (overlaps(args.workspace, need, args.out, out_bytes) || overlaps(args.out, out_bytes, args.q, q_bytes) ||
        overlaps(args.out, out_bytes, args.k, kv_bytes) || overlaps(args.out, out_bytes, args.v, kv_bytes))
      throw std::runtime_error("attend_sol: out overlaps workspace or q/k/v");
  } else {
    if (overlaps(args.workspace, need, args.qkv, qkv_bytes) || overlaps(args.qkv, qkv_bytes, args.out, out_bytes))
      throw std::runtime_error("attend_sol: out overlaps workspace or qkv");
  }

  const SolWorkspace ws = carve_workspace(args.workspace, args.rows, kv, args.heads);

  // 1) staging：bf16 → fp16（含 norm/rope 与行置换）。
  const Source src = source(args, plan.rows.active_rows);
  const dim3 grid(args.heads, (args.rows + kPrepWarps - 1) / kPrepWarps);
  prep_sol_kernel<<<grid, kPrepThreads, 0, stream>>>(src, plan.order, args.rows, args.heads, ws.q, ws.k, ws.v);

  // 2) CSR：dense 走全选，routed 走 Sol-Attn 阈值路由。
  RouteCsr route{};
  if (plan.keys == Keys::routed) {
    RouteParams params;
    params.tau = plan.tau > 0.f ? plan.tau : 1.0f;
    params.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    params.neighbor = 1;
    // 上游 topk 是「比例」（默认 0.2），Sol-Attn 的 topk_k 是「每行至少保留 K 块」——
    // 语义不等价（R7）。这里按设计文档 §4.3 的换算：topk_k = max(1, round(topk * NB))。
    const int nb = (kv + kBlockN - 1) / kBlockN;
    params.topk_k = plan.topk > 0.f ? std::max(1, int(std::lround(plan.topk * double(nb)))) : 0;
    route_csr(ws.q, ws.k, args.rows, kv, args.heads, params, &route, ws.route,
              sizes::route_scratch_bytes(args.rows, kv, args.heads), stream, ws.csr);
  } else {
    route_csr_dense(args.rows, kv, args.heads, &route, stream, ws.csr);
  }
  if (route.block_count == nullptr || route.block_offset == nullptr)
    throw std::runtime_error("attend_sol: CSR routing failed");

  // 3) FA2 sm70。
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  run_fp16(ws.q, ws.k, ws.v, ws.o, args.rows, kv, args.heads, scale, to_csr(route), ws.fa2,
           sizes::fa2_scratch_bytes(args.rows, args.heads), stream);

  // 4) 回写：fp16 → bf16 + 行置换（只写活跃行）。
  convert_fp16_to_bf16_ordered(ws.o, args.out, args.rows, width, width, width, plan.order,
                               plan.rows.active_rows, stream);
}

}  // namespace tela::attn::sol
