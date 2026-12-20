// sm_70 fp16 attention —— CSR 稀疏路由核（Sol-Attn 路由语义）。
//
// 权威参照：**插件公开的 routing.py**（唯一有源码的实现）
//   /vol2/1000/AI/tela-sm70/src/solattn/routing.py
//   （ComfyUI 容器内同一份：/root/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-SolAttn-V100/routing.py）
//
// 本文件对应 fork 的 `solattn_route.cu` 里的 5 个 kernel（fork 只有 .obj，没有源码，
// 签名是从 PTX 反解的，见设计文档 §2.7）。本实现按 routing.py 的语义重写，
// 核名与签名形状保持一致，便于与 fork 对照。
//
// 5 个核：
//   pool_blocks_kernel : fp16 [S,H,D] → 块均值 fp32 [NB,H,D]      （PTX 反解：grid(NB,H)，block=D）
//   kc_stats_kernel    : kc → 每 (h,d) 的 mean / var              （E[k²]-E[k]²，clamp ≥ 0）
//   threshold_kernel   : qc + mean + var → 阈值 [NQB,H]（log2 域）
//   dense_csr_kernel   : 全选 CSR（对比 / 调试用）
//   route_csr_kernel   : 阈值 + 邻域 ±1 + sink + topk 保底 → CSR
//
// 与 routing.py 的逐项对应（实现时对着它抄，别凭印象）：
//
//  routing.py:57-75  块均值
//      qc = sum(64 个 token).float() / 64      ← 注意 sum 是在 **fp16 张量** 上做的：
//      torch 对 half 的 sum 用 float 累加、结果落回 fp16，再 .float() / 64。
//      所以本核必须复刻这个「落回 fp16」的取整点（__float2half），否则块均值差 ~1e-3。
//      尾块（S 不是 64 的整数倍）用**有效长度**求均值（routing.py:70-74），不是补零。
//
//  routing.py:77-79  kc_mean / kc_var（fp32，H×D）
//  routing.py:80-82  阈值
//      mean = (qc·kc_mean) * ls ; var = (qc²·kc_var) * ls² ; th = mean + tau*sqrt(var+1e-6)
//      ls = scale * log2(e)
//  routing.py:111-132 路由掩码
//      scores = (qc·kc) * ls          ← 先点积、后乘 ls（不是把 kc 预先乘 ls）
//      sel = scores >= th              ← 是 >=，不是 >
//      | 邻域 |j - qb| <= neighbor      ← qb 是**全局** query 块号
//      | sink 块 [lo, hi)               ← key 块区间恒选
//      | sink_tokens > 0 → 前 ceil(sink_tokens/64) 块恒选
//      topk_k > 0 → th = min(th, 第 topk_k 大的分数)（每行至少保留 topk_k 块）
//  routing.py:135-168 CSR
//      行序 (head 外层, query 块内层)：row = h*NQB + qb
//      off[row][slot] = 选中块号 * 64      ← 存的是 **token 起始偏移**，不是块号
//      cnt[row] = 选中块数；超出 NNZ_S 时按块号升序截断
//      ccnt 全 0、cidx 全 0（NNZ_V = 1）—— 填非 0 会让 FA2 内核走 column 分支越界读。
//
// 尺度约定：q/k 的布局是 [S][H][D]（D = 128），与 routing.py 的 [S,H,D] 一致，
// 也与 PR1 的 staging 布局一致（row stride = H*D）。

#include "sol.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

namespace tela::attn::sol {
namespace {

constexpr int kBlock = 64;  // 块大小（= FA2 的 kBlockN = kBlockM = 64）
constexpr float kLog2E = 1.4426950408889634f;

inline size_t align_up(size_t n) { return (n + 255) / 256 * 256; }

// 块均值：[S,H,D] fp16 → [NB,H,D] fp32。
// 网格 (NB, H)，每线程一个通道 d。
__global__ void pool_blocks_kernel(const __half* __restrict__ in, int S, int H, int D, int NB,
                                   float* __restrict__ out) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (b >= NB || d >= D) return;

  const int start = b * kBlock;
  const int count = min(kBlock, S - start);  // 尾块用有效长度（routing.py:70-74）

  float acc = 0.f;
  for (int t = 0; t < count; ++t) {
    acc += __half2float(in[(static_cast<long long>(start + t) * H + h) * D + d]);
  }
  // routing.py 的 sum 是 fp16 张量的 sum：torch 用 float 累加、结果落回 fp16，
  // 之后才 .float() / 有效长度。这里照抄这个取整点。
  const float s = __half2float(__float2half(acc));
  out[(static_cast<long long>(b) * H + h) * D + d] = s / static_cast<float>(count);
}

// kc 的逐 (h,d) 统计量：mean = E[k]，var = E[k²]-E[k]²（clamp ≥ 0）。
__global__ void kc_stats_kernel(const float* __restrict__ kc, int NB, int H, int D,
                                float* __restrict__ mean_out, float* __restrict__ var_out) {
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= D) return;

  float sum = 0.f;
  float sum_sq = 0.f;
  for (int b = 0; b < NB; ++b) {
    const float v = kc[(static_cast<long long>(b) * H + h) * D + d];
    sum += v;
    sum_sq += v * v;
  }
  const float inv = 1.f / static_cast<float>(NB);
  const float mean = sum * inv;
  float var = sum_sq * inv - mean * mean;
  if (!(var > 0.f)) var = 0.f;  // clamp_min(0)（顺带把 NaN 归零）
  mean_out[static_cast<long long>(h) * D + d] = mean;
  var_out[static_cast<long long>(h) * D + d] = var;
}

// 每 (query 块, head) 的 diag 阈值（log2 域）。
__global__ void threshold_kernel(const float* __restrict__ qc, const float* __restrict__ kc_mean,
                                 const float* __restrict__ kc_var, int NQB, int H, int D, float tau,
                                 float ls, float* __restrict__ th_out) {
  const int qb = blockIdx.x;
  const int h = blockIdx.y;
  if (qb >= NQB) return;

  const float* __restrict__ q = qc + (static_cast<long long>(qb) * H + h) * D;
  const float* __restrict__ m = kc_mean + static_cast<long long>(h) * D;
  const float* __restrict__ v = kc_var + static_cast<long long>(h) * D;

  float mean = 0.f;
  float var = 0.f;
  for (int d = 0; d < D; ++d) {
    const float qd = q[d];
    mean += qd * m[d];
    var += (qd * qd) * v[d];
  }
  mean *= ls;
  var *= ls * ls;
  th_out[static_cast<long long>(qb) * H + h] = mean + tau * sqrtf(var + 1e-6f);
}

// 全选 CSR：每行选中全部 NB 块，off 存 token 起始偏移 j*64。
__global__ void dense_csr_kernel(int num_rows, int heads, int NB, int nnz_s,
                                 int* __restrict__ block_count, int* __restrict__ block_offset) {
  const int total = num_rows * heads;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= total) return;

  block_count[row] = NB;
  int* __restrict__ base = block_offset + static_cast<long long>(row) * nnz_s;
  for (int j = 0; j < NB; ++j) base[j] = j * kBlock;
  for (int j = NB; j < nnz_s; ++j) base[j] = 0;  // 多余槽位清零（同 routing.py 的 zeros）
}

// 路由 CSR：每线程一行（row = h*NQB + qb）。
//
// 分数：scores[row][j] = (qc·kc[j]) * ls —— 先点积后乘 ls（routing.py:117）。
// 掩码：scores >= th，| 邻域 ±neighbor（对比全局 query 块号），| sink 块区间，
//       | sink_tokens 前缀块；topk_k > 0 时 th 取 min(th, 第 topk_k 大的分数)。
// CSR ：cnt[row] = 选中数；off[row][slot] = 块号 * 64（升序，NNZ_S 截断）。
//
// 签名与 fork 的 route_csr_kernel 形状一致（3 指针 + 整数 + 3 指针），
// 差异见文件末尾「与 fork 签名的差异」一节。
__global__ void route_csr_kernel(const float* __restrict__ qc, const float* __restrict__ kc,
                                 const float* __restrict__ threshold, int NQB, int H, int D, int NB,
                                 int neighbor, int sink_lo, int sink_hi, int sink_tokens, int topk_k,
                                 float ls, int nnz_s, int* __restrict__ block_count,
                                 int* __restrict__ block_offset, float* __restrict__ scores) {
  const int total = H * NQB;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= total) return;

  const int h = row / NQB;
  const int qb = row - h * NQB;

  const float* __restrict__ q = qc + (static_cast<long long>(qb) * H + h) * D;
  float* __restrict__ sc = scores + static_cast<long long>(row) * NB;

  // 1) 分数
  for (int j = 0; j < NB; ++j) {
    const float* __restrict__ kj = kc + (static_cast<long long>(j) * H + h) * D;
    float s = 0.f;
    for (int d = 0; d < D; ++d) s += q[d] * kj[d];
    sc[j] = s * ls;
  }

  // 2) topk 保底：th = min(th, 第 topk_k 大的分数)（routing.py:118-121 的 kthvalue）。
  //    用「反复取最大值」实现；分数会被破坏，所以取完之后重算一遍。
  float th = threshold[static_cast<long long>(qb) * H + h];
  if (topk_k > 0 && NB > topk_k) {
    float kth = -3.0e38f;
    for (int r = 0; r < topk_k; ++r) {
      float best = -3.0e38f;
      int best_j = -1;
      for (int j = 0; j < NB; ++j) {
        if (sc[j] > best) {
          best = sc[j];
          best_j = j;
        }
      }
      if (best_j < 0) break;
      kth = best;
      sc[best_j] = -3.0e38f;
    }
    // routing.py:119-121：th = min(th, 第 topk_k 大的分数) —— 只能把阈值**调低**
    // （这才会「至少保留 topk_k 块」）。写成 max 会变成「最多保留」，语义反了。
    th = fminf(th, kth);
    // 重算分数（上面把选中的位置写成了 -inf）
    for (int j = 0; j < NB; ++j) {
      const float* __restrict__ kj = kc + (static_cast<long long>(j) * H + h) * D;
      float s = 0.f;
      for (int d = 0; d < D; ++d) s += q[d] * kj[d];
      sc[j] = s * ls;
    }
  }

  // 3) 掩码 + CSR
  const int sink_blocks = (sink_tokens > 0) ? ((sink_tokens + kBlock - 1) / kBlock) : 0;
  int* __restrict__ base = block_offset + static_cast<long long>(row) * nnz_s;
  int count = 0;
  for (int j = 0; j < NB; ++j) {
    bool sel = sc[j] >= th;
    if (!sel && neighbor > 0) {
      const int diff = j - qb;
      sel = (diff <= neighbor) && (diff >= -neighbor);
    }
    if (!sel && sink_hi > sink_lo) sel = (j >= sink_lo) && (j < sink_hi);
    if (!sel && sink_blocks > 0 && j < sink_blocks) sel = true;
    if (sel) {
      if (count < nnz_s) base[count] = j * kBlock;  // 升序写入
      ++count;
    }
  }
  block_count[row] = count < nnz_s ? count : nnz_s;
}

struct Workspace {
  float* kc = nullptr;       // [NB,H,D]
  float* qc = nullptr;       // [NQB,H,D]
  float* kc_mean = nullptr;  // [H,D]
  float* kc_var = nullptr;   // [H,D]
  float* threshold = nullptr;  // [NQB,H]
  float* scores = nullptr;   // [H*NQB, NB]
};

Workspace carve(char* p, int rows, int kv_rows, int heads) {
  const int nb = (kv_rows + kBlock - 1) / kBlock;
  const int nqb = (rows + kBlock - 1) / kBlock;
  Workspace w;
  w.kc = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(nb) * heads * kHeadDim * sizeof(float));
  w.qc = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(nqb) * heads * kHeadDim * sizeof(float));
  w.kc_mean = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(heads) * kHeadDim * sizeof(float));
  w.kc_var = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(heads) * kHeadDim * sizeof(float));
  w.threshold = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(nqb) * heads * sizeof(float));
  w.scores = reinterpret_cast<float*>(p);
  p += align_up(static_cast<size_t>(static_cast<size_t>(heads) * nqb) * nb * sizeof(float));
  return w;
}

}  // namespace

std::size_t route_workspace_bytes(int rows, int kv_rows, int heads) {
  const int kv = kv_rows > 0 ? kv_rows : rows;
  const int nb = (kv + kBlock - 1) / kBlock;
  const int nqb = (rows + kBlock - 1) / kBlock;
  size_t total = 0;
  total += align_up(static_cast<size_t>(nb) * heads * kHeadDim * sizeof(float));
  total += align_up(static_cast<size_t>(nqb) * heads * kHeadDim * sizeof(float));
  total += align_up(static_cast<size_t>(heads) * kHeadDim * sizeof(float));
  total += align_up(static_cast<size_t>(heads) * kHeadDim * sizeof(float));
  total += align_up(static_cast<size_t>(nqb) * heads * sizeof(float));
  total += align_up(static_cast<size_t>(static_cast<size_t>(heads) * nqb) * nb * sizeof(float));
  return total;
}

namespace {

// CSR 四个数组打包成一次分配：count / offset / column_count / column_index。
size_t csr_bytes(int rows_total, int nnz_s) {
  size_t total = 0;
  total += align_up(static_cast<size_t>(rows_total) * sizeof(int));
  total += align_up(static_cast<size_t>(rows_total) * nnz_s * sizeof(int));
  total += align_up(static_cast<size_t>(rows_total) * sizeof(int));
  total += align_up(static_cast<size_t>(rows_total) * sizeof(int));  // NNZ_V = 1
  return total;
}

void carve_csr(char* p, int rows_total, int nnz_s, RouteCsr* out) {
  out->block_count = reinterpret_cast<int*>(p);
  p += align_up(static_cast<size_t>(rows_total) * sizeof(int));
  out->block_offset = reinterpret_cast<int*>(p);
  p += align_up(static_cast<size_t>(rows_total) * nnz_s * sizeof(int));
  out->column_count = reinterpret_cast<int*>(p);
  p += align_up(static_cast<size_t>(rows_total) * sizeof(int));
  out->column_index = reinterpret_cast<int*>(p);
  p += align_up(static_cast<size_t>(rows_total) * sizeof(int));
  out->num_rows = 0;
  out->nnz_s = nnz_s;
  out->nnz_v = 1;
}

}  // namespace

void route_csr(const __half* q, const __half* k, int rows, int kv_rows, int heads,
               const RouteParams& params, RouteCsr* out, void* workspace,
               std::size_t workspace_bytes_in, cudaStream_t stream) {
  if (!q || !k || !out || rows <= 0 || heads <= 0) return;
  const int kv = kv_rows > 0 ? kv_rows : rows;
  const int nb = (kv + kBlock - 1) / kBlock;
  const int nqb = (rows + kBlock - 1) / kBlock;
  const int rows_total = heads * nqb;
  const int nnz_s = params.nnz_s > 0 ? params.nnz_s : (nb > 256 ? nb : 256);

  // CSR 显存（一次分配，route_csr_free 释放）
  if (!out->owned) {
    void* mem = nullptr;
    const size_t need = csr_bytes(rows_total, nnz_s);
    if (cudaMalloc(&mem, need) != cudaSuccess) {
      std::fprintf(stderr, "sol: route_csr cudaMalloc(%zu) failed\n", need);
      return;
    }
    out->owned = mem;
    carve_csr(static_cast<char*>(mem), rows_total, nnz_s, out);
  }
  out->num_rows = nqb;
  out->nnz_s = nnz_s;
  out->nnz_v = 1;

  // 工作区
  const size_t need = route_workspace_bytes(rows, kv, heads);
  void* ws = workspace;
  bool owned = false;
  if (!ws || workspace_bytes_in < need) {
    if (cudaMalloc(&ws, need) != cudaSuccess) {
      std::fprintf(stderr, "sol: route_csr cudaMalloc(%zu) failed\n", need);
      return;
    }
    owned = true;
  }
  Workspace w = carve(static_cast<char*>(ws), rows, kv, heads);

  const float scale = params.scale > 0.f ? params.scale : (1.0f / std::sqrt(static_cast<float>(kHeadDim)));
  const float ls = scale * kLog2E;

  // 1) 块均值：k → kc、q → qc
  dim3 grid_pool(nb, heads);
  pool_blocks_kernel<<<grid_pool, kHeadDim, 0, stream>>>(k, kv, heads, kHeadDim, nb, w.kc);
  pool_blocks_kernel<<<dim3(nqb, heads), kHeadDim, 0, stream>>>(q, rows, heads, kHeadDim, nqb, w.qc);

  // 2) kc 的统计量
  kc_stats_kernel<<<dim3(1, heads), kHeadDim, 0, stream>>>(w.kc, nb, heads, kHeadDim, w.kc_mean,
                                                            w.kc_var);

  // 3) 阈值
  threshold_kernel<<<dim3(nqb, heads), kHeadDim, 0, stream>>>(w.qc, w.kc_mean, w.kc_var, nqb, heads,
                                                               kHeadDim, params.tau, ls, w.threshold);

  // 4) 路由 → CSR
  {
    const int threads = 128;
    const int blocks = (rows_total + threads - 1) / threads;
    route_csr_kernel<<<blocks, threads, 0, stream>>>(
        w.qc, w.kc, w.threshold, nqb, heads, kHeadDim, nb, params.neighbor, params.sink_block_lo,
        params.sink_block_hi, params.sink_tokens, params.topk_k, ls, nnz_s, out->block_count,
        out->block_offset, w.scores);
  }

  // 5) column 模式不用：ccnt 全 0、cidx 全 0（NNZ_V = 1）。
  //    填非 0 会让 FA2 内核走 column 分支、按列索引读 column_index → 越界。
  cudaMemsetAsync(out->column_count, 0, static_cast<size_t>(rows_total) * sizeof(int), stream);
  cudaMemsetAsync(out->column_index, 0, static_cast<size_t>(rows_total) * sizeof(int), stream);

  if (owned) {
    cudaStreamSynchronize(stream);
    cudaFree(ws);
  }
}

void route_csr_dense(int rows, int kv_rows, int heads, RouteCsr* out, cudaStream_t stream) {
  if (!out || rows <= 0 || heads <= 0) return;
  const int kv = kv_rows > 0 ? kv_rows : rows;
  const int nb = (kv + kBlock - 1) / kBlock;
  const int nqb = (rows + kBlock - 1) / kBlock;
  const int rows_total = heads * nqb;
  const int nnz_s = nb > 256 ? nb : 256;

  if (!out->owned) {
    void* mem = nullptr;
    const size_t need = csr_bytes(rows_total, nnz_s);
    if (cudaMalloc(&mem, need) != cudaSuccess) {
      std::fprintf(stderr, "sol: route_csr_dense cudaMalloc(%zu) failed\n", need);
      return;
    }
    out->owned = mem;
    carve_csr(static_cast<char*>(mem), rows_total, nnz_s, out);
  }
  out->num_rows = nqb;
  out->nnz_s = nnz_s;
  out->nnz_v = 1;

  const int threads = 128;
  const int blocks = (rows_total + threads - 1) / threads;
  dense_csr_kernel<<<blocks, threads, 0, stream>>>(nqb, heads, nb, nnz_s, out->block_count,
                                                    out->block_offset);
  cudaMemsetAsync(out->column_count, 0, static_cast<size_t>(rows_total) * sizeof(int), stream);
  cudaMemsetAsync(out->column_index, 0, static_cast<size_t>(rows_total) * sizeof(int), stream);
}

void route_csr_free(RouteCsr* csr) {
  if (!csr) return;
  if (csr->owned) {
    cudaFree(csr->owned);
    csr->owned = nullptr;
  }
  csr->block_count = nullptr;
  csr->block_offset = nullptr;
  csr->column_count = nullptr;
  csr->column_index = nullptr;
}

void route_csr_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k, int rows, int kv_rows, int heads,
                    const RouteParams& params, RouteCsr* out, void* workspace,
                    std::size_t workspace_bytes_in, cudaStream_t stream) {
  if (!q || !k) return;
  const int kv = kv_rows > 0 ? kv_rows : rows;
  const size_t q_bytes = static_cast<size_t>(rows) * heads * kHeadDim * sizeof(__half);
  const size_t k_bytes = static_cast<size_t>(kv) * heads * kHeadDim * sizeof(__half);

  __half* q_half = nullptr;
  __half* k_half = nullptr;
  if (cudaMalloc(&q_half, q_bytes) != cudaSuccess) return;
  if (cudaMalloc(&k_half, k_bytes) != cudaSuccess) {
    cudaFree(q_half);
    return;
  }
  convert_bf16_to_fp16(q, q_half, rows, heads * kHeadDim, heads * kHeadDim, heads * kHeadDim, stream);
  convert_bf16_to_fp16(k, k_half, kv, heads * kHeadDim, heads * kHeadDim, heads * kHeadDim, stream);

  route_csr(q_half, k_half, rows, kv, heads, params, out, workspace, workspace_bytes_in, stream);

  cudaStreamSynchronize(stream);
  cudaFree(q_half);
  cudaFree(k_half);
}

}  // namespace tela::attn::sol
