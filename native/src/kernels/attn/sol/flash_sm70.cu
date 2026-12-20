// sm_70 fp16 attention —— FA2 sm70 稀疏内核的 launcher。
//
// 背景（设计文档 §6）：FA2 的 `flash_api.cpp` 是 torch 扩展入口（TORCH_CHECK /
// at::Tensor），tela 没有 torch，所以必须自写 launcher；但参数填充逻辑照抄
// `flash_api.cpp` 的 `set_params_fprop`（官方唯一权威来源），只把 torch 张量
// 换成裸设备指针。
//
// 本文件同时提供 bf16 入口（`run`）：内部做 bf16→fp16 staging、调 FA2 内核、
// fp16→bf16 回写 —— 上游 attn::Args 的张量全是 bf16，而 FA2 sm70 内核是
// fp16（Element = half）。
//
// 三个实测踩过的坑（不要再踩）：
//   1. `params.softmax_lse_ptr` 必须指向有效显存：kernel 会写每行的 softmax 分母。
//   2. `params.p_dropout` 存的是**保留概率**（官方写法 `1.f - p_dropout`），
//      dropout 关闭时是 1.0，不是 0（写成 0 会让 rp_dropout = 1/0 = inf）。
//   3. `cu_seqlens_q` / `cu_seqlens_k` 必须传（varlen kernel 靠它读序列边界），
//      传 nullptr 会空指针解引用。

#include "sol.h"

#include "flash_sparse.h"
#include "namespace_config.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

namespace tela::attn::sol {
namespace {

constexpr size_t kAlign = 256;

inline size_t align_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

inline long long round_up(long long n, long long m) { return (n + m - 1) / m * m; }

// fp16 路径的暂存：softmax_lse / rng_state / cu_seqlens。
struct Fp16Scratch {
  float* lse = nullptr;
  uint64_t* rng = nullptr;
  int* cu_q = nullptr;
  int* cu_k = nullptr;
};

Fp16Scratch carve_fp16(char* p, int rows, int heads) {
  Fp16Scratch s;
  s.lse = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(heads) * static_cast<size_t>(rows) * sizeof(float));
  s.rng = reinterpret_cast<uint64_t*>(p);
  p += align_up(2 * sizeof(uint64_t));
  s.cu_q = reinterpret_cast<int*>(p);
  p += align_up(2 * sizeof(int));
  s.cu_k = reinterpret_cast<int*>(p);
  return s;
}

// bf16 → fp16。src 的行跨度由 src_row_stride 给出（元素数），dst 是紧凑的
// [rows][width]。
__global__ void convert_to_fp16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst,
                                long long rows, long long width, long long src_row_stride) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * width) return;
  const long long row = idx / width;
  const long long col = idx - row * width;
  dst[idx] = __float2half(__bfloat162float(src[row * src_row_stride + col]));
}

// fp16 → bf16（回写上游 out）。
__global__ void convert_to_bf16(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                long long rows, long long width, long long dst_row_stride) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * width) return;
  const long long row = idx / width;
  const long long col = idx - row * width;
  dst[row * dst_row_stride + col] = __float2bfloat16(__half2float(src[idx]));
}

// 填 Flash_fwd_params_sparse 并调用 FA2 sm70 内核。
// 字段来源：flash_api.cpp 的 set_params_fprop（fwd）+ mha_varlen_fwd_sparse 的稀疏部分。
void launch_fa2(const __half* q, const __half* k, const __half* v, __half* o, int rows, int kv_rows,
                int heads, float scale, const Csr& csr, const Fp16Scratch& scratch,
                cudaStream_t stream) {
  FLASH_NAMESPACE::Flash_fwd_params_sparse params{};

  const long long width = static_cast<long long>(heads) * kHeadDim;

  params.b = 1;
  params.h = heads;
  params.h_k = heads;
  params.h_h_k_ratio = 1;

  params.seqlen_q = rows;
  params.seqlen_k = kv_rows;
  params.seqlen_q_rounded = static_cast<int>(round_up(rows, 128));
  params.seqlen_k_rounded = static_cast<int>(round_up(kv_rows, 128));
  params.d = kHeadDim;
  params.d_rounded = kHeadDim;
  params.rotary_dim = 0;
  params.total_q = rows;

  // 布局 [rows][heads][128]：行跨度 = heads * 128，head 跨度 = 128。
  params.q_ptr = const_cast<__half*>(q);
  params.k_ptr = const_cast<__half*>(k);
  params.v_ptr = const_cast<__half*>(v);
  params.o_ptr = o;
  params.q_row_stride = width;
  params.k_row_stride = width;
  params.v_row_stride = width;
  params.o_row_stride = width;
  params.q_head_stride = kHeadDim;
  params.k_head_stride = kHeadDim;
  params.v_head_stride = kHeadDim;
  params.o_head_stride = kHeadDim;
  // varlen（cu_seqlens != nullptr）时官方不设 batch stride。
  params.q_batch_stride = 0;
  params.k_batch_stride = 0;
  params.v_batch_stride = 0;
  params.o_batch_stride = 0;

  // softmax 缩放：官方 set_params_fprop 的 softcap <= 0 分支。
  params.softcap = 0.f;
  params.scale_softmax = scale;
  params.scale_softmax_log2 = scale * 1.44269504088896340736f;  // log2(e)

  // dropout 关闭：官方写的是 1.f - p_dropout，即保留概率 = 1.0。
  params.p_dropout = 1.f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.f;
  params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;

  // 序列边界（batch = 1，单序列）：cu_seqlens 必须有效。
  params.cu_seqlens_q = scratch.cu_q;
  params.cu_seqlens_k = scratch.cu_k;
  params.is_seqlens_k_cumulative = true;

  // 非 causal、非 local：官方传 window_size_left = -1, window_size_right = -1。
  params.is_causal = false;
  params.window_size_left = -1;
  params.window_size_right = -1;

  // kernel 会写 softmax_lse（每行分母）与 rng_state → 必须是有效显存。
  params.softmax_lse_ptr = scratch.lse;
  params.softmax_lseaccum_ptr = nullptr;
  params.p_ptr = nullptr;
  params.oaccum_ptr = nullptr;
  params.rng_state = scratch.rng;

  params.is_bf16 = false;  // FA2 sm70 内核是 fp16
  params.unpadded_lse = true;

  // CSR。
  params.block_count = csr.block_count;
  params.block_offset = csr.block_offset;
  params.column_count = csr.column_count;
  params.column_index = csr.column_index;
  params.NUM_ROWS = csr.num_rows;
  params.NNZ_S = csr.nnz_s;
  params.NNZ_V = csr.nnz_v;

  FLASH_NAMESPACE::run_mha_fwd_sparse_<128, false>(params, stream);
}

}  // namespace

std::size_t workspace_bytes_fp16(int rows, int heads) {
  size_t total = 0;
  total += align_up(static_cast<size_t>(heads) * static_cast<size_t>(rows) * sizeof(float));
  total += align_up(2 * sizeof(uint64_t));
  total += align_up(2 * sizeof(int));
  total += align_up(2 * sizeof(int));
  return total;
}

std::size_t workspace_bytes(int rows, int kv_rows, int heads) {
  const int kv = kv_rows > 0 ? kv_rows : rows;
  const size_t width = static_cast<size_t>(heads) * kHeadDim;
  size_t total = 0;
  total += align_up(static_cast<size_t>(rows) * width * sizeof(__half));  // q staging
  total += align_up(static_cast<size_t>(kv) * width * sizeof(__half));    // k staging
  total += align_up(static_cast<size_t>(kv) * width * sizeof(__half));    // v staging
  total += align_up(static_cast<size_t>(rows) * width * sizeof(__half));  // o staging
  total += workspace_bytes_fp16(rows, heads);
  return total;
}

void run_fp16(const __half* q, const __half* k, const __half* v, __half* out, int rows, int kv_rows,
              int heads, float scale, const Csr& csr, void* workspace,
              std::size_t workspace_bytes_in, cudaStream_t stream) {
  if (!q || !k || !v || !out || rows <= 0 || heads <= 0) return;
  const int kv = kv_rows > 0 ? kv_rows : rows;

  const size_t need = workspace_bytes_fp16(rows, heads);
  void* ws = workspace;
  bool owned = false;
  if (!ws || workspace_bytes_in < need) {
    if (cudaMalloc(&ws, need) != cudaSuccess) {
      std::fprintf(stderr, "sol: cudaMalloc(%zu) failed\n", need);
      return;
    }
    owned = true;
  }

  Fp16Scratch scratch = carve_fp16(static_cast<char*>(ws), rows, heads);

  // cu_seqlens：varlen kernel 靠它读序列边界。
  const int cu_q_host[2] = {0, rows};
  const int cu_k_host[2] = {0, kv};
  cudaMemcpyAsync(scratch.cu_q, cu_q_host, sizeof(cu_q_host), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(scratch.cu_k, cu_k_host, sizeof(cu_k_host), cudaMemcpyHostToDevice, stream);

  launch_fa2(q, k, v, out, rows, kv, heads, scale, csr, scratch, stream);

  if (owned) {
    cudaStreamSynchronize(stream);
    cudaFree(ws);
  }
}

void run(const Args& args, const Csr& csr, cudaStream_t stream) {
  if (!args.q || !args.k || !args.v || !args.out || args.rows <= 0 || args.heads <= 0) return;
  const int rows = args.rows;
  const int kv = args.kv_rows > 0 ? args.kv_rows : rows;
  const int heads = args.heads;
  const long long width = static_cast<long long>(heads) * kHeadDim;
  const long long q_stride = args.q_row_stride > 0 ? args.q_row_stride : width;
  const long long kv_stride = args.kv_row_stride > 0 ? args.kv_row_stride : width;
  const long long out_stride = args.out_row_stride > 0 ? args.out_row_stride : width;

  const size_t need = workspace_bytes(rows, kv, heads);
  void* ws = args.workspace;
  bool owned = false;
  if (!ws || args.workspace_bytes < need) {
    if (cudaMalloc(&ws, need) != cudaSuccess) {
      std::fprintf(stderr, "sol: cudaMalloc(%zu) failed\n", need);
      return;
    }
    owned = true;
  }

  // staging 布局：[rows][heads][128]（紧凑）。
  char* p = static_cast<char*>(ws);
  __half* q_stage = reinterpret_cast<__half*>(p);
  p += align_up(static_cast<size_t>(rows) * width * sizeof(__half));
  __half* k_stage = reinterpret_cast<__half*>(p);
  p += align_up(static_cast<size_t>(kv) * width * sizeof(__half));
  __half* v_stage = reinterpret_cast<__half*>(p);
  p += align_up(static_cast<size_t>(kv) * width * sizeof(__half));
  __half* o_stage = reinterpret_cast<__half*>(p);
  p += align_up(static_cast<size_t>(rows) * width * sizeof(__half));

  const int threads = 256;
  const long long q_elems = static_cast<long long>(rows) * width;
  const long long kv_elems = static_cast<long long>(kv) * width;
  convert_to_fp16<<<static_cast<int>((q_elems + threads - 1) / threads), threads, 0, stream>>>(
      args.q, q_stage, rows, width, q_stride);
  convert_to_fp16<<<static_cast<int>((kv_elems + threads - 1) / threads), threads, 0, stream>>>(
      args.k, k_stage, kv, width, kv_stride);
  convert_to_fp16<<<static_cast<int>((kv_elems + threads - 1) / threads), threads, 0, stream>>>(
      args.v, v_stage, kv, width, kv_stride);

  Fp16Scratch scratch = carve_fp16(p, rows, heads);
  const int cu_q_host[2] = {0, rows};
  const int cu_k_host[2] = {0, kv};
  cudaMemcpyAsync(scratch.cu_q, cu_q_host, sizeof(cu_q_host), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(scratch.cu_k, cu_k_host, sizeof(cu_k_host), cudaMemcpyHostToDevice, stream);

  launch_fa2(q_stage, k_stage, v_stage, o_stage, rows, kv, heads,
             1.0f / std::sqrt(static_cast<float>(kHeadDim)), csr, scratch, stream);

  convert_to_bf16<<<static_cast<int>((q_elems + threads - 1) / threads), threads, 0, stream>>>(
      o_stage, args.out, rows, width, out_stride);

  if (owned) {
    cudaStreamSynchronize(stream);
    cudaFree(ws);
  }
}

}  // namespace tela::attn::sol
