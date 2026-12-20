#pragma once

// sm_70 (Volta / V100) fp16 attention 后端 —— 对外声明。
//
// 本 PR（PR1）只提供「基础件」：
//   * Csr      —— FA2 稀疏内核要求的 CSR（flash_sparse.h:8-17）
//   * Args     —— 上游 attn::Args 风格的输入（bf16 q/k/v + 维度 + 步长）
//   * run()    —— bf16 入口：内部 bf16→fp16 staging → FA2 sm70 内核 → fp16→bf16 回写
//   * run_fp16() —— 裸 fp16 入口：FA2 契约的直接封装（不做 dtype 转换）
//
// 不含上游接线（attn.cu / prepare.cu / dense.cu 的新 Path 分支）——那是 PR3。
//
// 布局约定（与设计文档 §2.3 一致）：
//   q/k/v/out 的 staging 布局是 [rows][heads][128]（行 = attention 行，head 次之）。
//   因此 FA2 的 row stride = heads * 128，head stride = 128。
//
// CSR 约定（与设计文档 §4.2、插件 routing.py 一致）：
//   * 行序是 (head 外层, q-block 内层)，即 kernel 索引 (bidh * NUM_ROWS + m_block)。
//   * block_offset 存的是**块起始 token 下标**（n * 64），不是块号。
//   * column_count 全 0 = 不用 column 模式；column_index 的列数 NNZ_V = 1。

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::attn::sol {

// FA2 sm70 内核只实例化了 head_dim = 128（flash_fwd_sparse_hdim128_sm70.cu）。
inline constexpr int kHeadDim = 128;
// FA2 的 Q 侧块大小（kBlockM）：NUM_ROWS = ceil(seqlen_q / kBlockM)。
inline constexpr int kBlockM = 64;
// FA2 的 K 侧块大小（kBlockN）：CSR 的 block_offset 指向 64-token 块的起始下标。
inline constexpr int kBlockN = 64;

// FA2 稀疏内核要求的 CSR（flash_sparse.h）。
struct Csr {
  const int* block_count = nullptr;   // [h * NUM_ROWS]
  const int* block_offset = nullptr;  // [h * NUM_ROWS][NNZ_S]，存 token 起始下标
  const int* column_count = nullptr;  // [h * NUM_ROWS]，全 0 = 不用 column 模式
  const int* column_index = nullptr;  // [h * NUM_ROWS][NNZ_V]
  int num_rows = 0;                   // NUM_ROWS = ceil(seqlen_q / 64)
  int nnz_s = 0;
  int nnz_v = 0;
};

// 上游 attn::Args 风格（只保留 attention 需要的字段）。
struct Args {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  __nv_bfloat16* out = nullptr;
  long long q_row_stride = 0;    // 每行元素数；0 → heads * kHeadDim
  long long kv_row_stride = 0;   // 每行元素数；0 → heads * kHeadDim
  long long out_row_stride = 0;  // 每行元素数；0 → heads * kHeadDim
  int rows = 0;
  int kv_rows = 0;  // 0 → rows
  int heads = 0;
  void* workspace = nullptr;        // 可选：调用者提供的暂存区
  std::size_t workspace_bytes = 0;  // 必须 ≥ workspace_bytes(rows, kv_rows, heads)
};

// bf16 路径需要的暂存字节数（staging + softmax_lse + rng_state + cu_seqlens）。
std::size_t workspace_bytes(int rows, int kv_rows, int heads);

// 裸 fp16 路径需要的暂存字节数（softmax_lse + rng_state + cu_seqlens）。
std::size_t workspace_bytes_fp16(int rows, int heads);

// bf16 入口：staging + FA2 + 回写。workspace 为 nullptr 时内部临时分配。
// csr 必须覆盖 Q 侧全部分块（num_rows = ceil(rows / 64)）。
void run(const Args& args, const Csr& csr, cudaStream_t stream);

// 裸 fp16 入口：q/k/v/out 均为设备端 fp16 指针，布局 [rows][heads][128]（out 同）。
// workspace 只放 softmax_lse / rng_state / cu_seqlens（见 workspace_bytes_fp16）；
// 传 nullptr 则内部临时分配。
void run_fp16(const __half* q, const __half* k, const __half* v, __half* out, int rows,
              int kv_rows, int heads, float scale, const Csr& csr, void* workspace,
              std::size_t workspace_bytes, cudaStream_t stream);

}  // namespace tela::attn::sol
