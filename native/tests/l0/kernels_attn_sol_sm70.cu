// ============================================================
// sm70 fp16 attention —— 数值验证（PR1 基础件）
//
// 判据：**全选 CSR**（每个 query block 选中全部 K 块）时，FA2 sm70 稀疏结果
//       必须等于 dense attention。
//       rel-L2 < 1e-2（fp16 精度级别；已验证的参考值是 2.7e-4 ~ 3.4e-4）。
//
// 覆盖两条入口：
//   A. sol::run_fp16 —— 裸 fp16 入口（FA2 契约的直接封装）
//   B. sol::run      —— bf16 入口（staging 转换 + 回写）
//
// 参考实现是本文件里**独立写的** dense attention（fp32 累加、online 两遍扫描），
// 与 FA2 内核没有任何共享代码。
//
// 编译目标：tela_attn_sm70（arch 70 专用）+ 本文件。
// 运行：需要 sm_70 设备（V100）。
// ============================================================

#include "kernels/attn/sol/sol.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using tela::attn::sol::Args;
using tela::attn::sol::Csr;

namespace {

#define CUDA_CHECK(x)                                                                 \
  do {                                                                               \
    cudaError_t _e = (x);                                                            \
    if (_e != cudaSuccess) {                                                         \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

// ---- 独立 dense attention 参考（fp32）----
// 布局：[rows][heads][d]（与 sol staging 一致）
__global__ void dense_reference_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                                       const __half* __restrict__ v, float* __restrict__ out,
                                       int rows, int kv_rows, int heads, int d, float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over rows * heads
  if (idx >= rows * heads) return;
  const int h = idx / rows;
  const int r = idx - h * rows;

  // 布局：[rows][heads][d] —— 与 sol staging / FA2 的 (seqlen, h, d) + stride 一致。
  const __half* qp = q + (static_cast<size_t>(r) * heads + h) * d;
  const __half* kbase = k + static_cast<size_t>(h) * d;  // 第 j 个 token 在 j*heads + h
  const __half* vbase = v + static_cast<size_t>(h) * d;
  float* op = out + (static_cast<size_t>(r) * heads + h) * d;

  float qf[128];
  for (int t = 0; t < d; ++t) qf[t] = __half2float(qp[t]);

  // 第一遍：最大 logit
  float m = -3.0e38f;
  for (int j = 0; j < kv_rows; ++j) {
    const __half* kj = kbase + static_cast<size_t>(j) * heads * d;
    float s = 0.f;
    for (int t = 0; t < d; ++t) s += qf[t] * __half2float(kj[t]);
    s *= scale;
    m = fmaxf(m, s);
  }

  // 第二遍：exp / 累加
  float sum = 0.f;
  for (int t = 0; t < d; ++t) op[t] = 0.f;
  for (int j = 0; j < kv_rows; ++j) {
    const __half* kj = kbase + static_cast<size_t>(j) * heads * d;
    float s = 0.f;
    for (int t = 0; t < d; ++t) s += qf[t] * __half2float(kj[t]);
    s *= scale;
    const float p = expf(s - m);
    sum += p;
    const __half* vj = vbase + static_cast<size_t>(j) * heads * d;
    for (int t = 0; t < d; ++t) op[t] += p * __half2float(vj[t]);
  }
  const float inv = sum > 0.f ? 1.f / sum : 0.f;
  for (int t = 0; t < d; ++t) op[t] *= inv;
}

// ---- 全选 CSR ----
// 行序 = (head 外层, q-block 内层)：kernel 索引 (bidh * NUM_ROWS + m_block)。
// block_offset 存的是**块起始 token 下标**（n * 64），不是块号。
// column_count 全 0 → 不用 column 模式；NNZ_V = 1。
struct CsrHost {
  std::vector<int> block_count;
  std::vector<int> block_offset;
  std::vector<int> column_count;
  std::vector<int> column_index;
  int num_rows = 0;
  int nnz_s = 0;
  int nnz_v = 0;
};

CsrHost full_select_csr(int heads, int rows, int kv_rows) {
  const int num_rows = (rows + 63) / 64;
  const int num_k_blocks = (kv_rows + 63) / 64;
  const int nnz_s = num_k_blocks > 256 ? num_k_blocks : 256;
  const int nnz_v = 1;
  const size_t rows_total = static_cast<size_t>(heads) * num_rows;

  CsrHost c;
  c.num_rows = num_rows;
  c.nnz_s = nnz_s;
  c.nnz_v = nnz_v;
  c.block_count.assign(rows_total, num_k_blocks);
  c.block_offset.assign(rows_total * nnz_s, 0);
  c.column_count.assign(rows_total, 0);
  c.column_index.assign(rows_total * nnz_v, 0);
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < num_rows; ++r) {
      const size_t base = static_cast<size_t>(h) * num_rows + r;
      for (int n = 0; n < num_k_blocks; ++n) c.block_offset[base * nnz_s + n] = n * 64;
    }
  }
  return c;
}

struct Metrics {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

Metrics compare(const std::vector<float>& got, const std::vector<float>& ref) {
  Metrics m;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double diff = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += diff * diff;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    m.max_abs = std::fmax(m.max_abs, std::fabs(diff));
  }
  m.rel_l2 = den > 0.0 ? std::sqrt(num / den) : 0.0;
  return m;
}

// 伪随机输入（固定种子，可复现）
void fill_random(std::vector<float>& out, unsigned& seed) {
  for (size_t i = 0; i < out.size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    out[i] = ((float)(seed >> 8) / (float)(1 << 24)) * 2.f - 1.f;
  }
}

bool run_case(int rows, int heads, unsigned& seed, cudaStream_t stream, double tol) {
  const int kv_rows = rows;
  const int d = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  const size_t qkv_n = static_cast<size_t>(rows) * heads * d;

  std::vector<float> qf(qkv_n), kf(qkv_n), vf(qkv_n);
  fill_random(qf, seed);
  fill_random(kf, seed);
  fill_random(vf, seed);

  // ---- 稠密参考的输入：fp16 值 ----
  std::vector<__half> qh(qkv_n), kh(qkv_n), vh(qkv_n);
  for (size_t i = 0; i < qkv_n; ++i) {
    qh[i] = __float2half(qf[i]);
    kh[i] = __float2half(kf[i]);
    vh[i] = __float2half(vf[i]);
  }

  __half *dq, *dk, *dv, *dout;
  CUDA_CHECK(cudaMalloc(&dq, qkv_n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&dk, qkv_n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&dv, qkv_n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&dout, qkv_n * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(dq, qh.data(), qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, kh.data(), qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, vh.data(), qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dout, 0, qkv_n * sizeof(__half)));

  // ---- dense 参考 ----
  float* dref;
  CUDA_CHECK(cudaMalloc(&dref, qkv_n * sizeof(float)));
  const int threads = 128;
  dense_reference_kernel<<<static_cast<int>((rows * heads + threads - 1) / threads), threads, 0, stream>>>(
      dq, dk, dv, dref, rows, kv_rows, heads, d, scale);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<float> ref(qkv_n);
  CUDA_CHECK(cudaMemcpy(ref.data(), dref, qkv_n * sizeof(float), cudaMemcpyDeviceToHost));

  // ---- CSR 上传 ----
  const CsrHost ch = full_select_csr(heads, rows, kv_rows);
  int *d_bc, *d_bo, *d_cc, *d_ci;
  CUDA_CHECK(cudaMalloc(&d_bc, ch.block_count.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_bo, ch.block_offset.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_cc, ch.column_count.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_ci, ch.column_index.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_bc, ch.block_count.data(), ch.block_count.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bo, ch.block_offset.data(), ch.block_offset.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cc, ch.column_count.data(), ch.column_count.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ci, ch.column_index.data(), ch.column_index.size() * sizeof(int), cudaMemcpyHostToDevice));

  Csr csr;
  csr.block_count = d_bc;
  csr.block_offset = d_bo;
  csr.column_count = d_cc;
  csr.column_index = d_ci;
  csr.num_rows = ch.num_rows;
  csr.nnz_s = ch.nnz_s;
  csr.nnz_v = ch.nnz_v;

  bool ok = true;

  // ---- 路径 A：裸 fp16 ----
  CUDA_CHECK(cudaMemset(dout, 0, qkv_n * sizeof(__half)));
  tela::attn::sol::run_fp16(dq, dk, dv, dout, rows, kv_rows, heads, scale, csr, nullptr, 0, stream);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  {
    std::vector<__half> got(qkv_n);
    CUDA_CHECK(cudaMemcpy(got.data(), dout, qkv_n * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> gotf(qkv_n);
    for (size_t i = 0; i < qkv_n; ++i) gotf[i] = __half2float(got[i]);
    const Metrics m = compare(gotf, ref);
    std::printf("  S=%-5d heads=%d  fp16 入口 : rel-L2 = %.6e  max-abs = %.6e  %s\n", rows, heads,
                m.rel_l2, m.max_abs, (m.rel_l2 < tol ? "PASS" : "FAIL"));
    if (!(m.rel_l2 < tol)) ok = false;
  }

  // ---- 路径 B：bf16 入口（staging 转换）----
  // bf16 输入：bf16 只有 8 位有效位，转 fp16 是**精确**的（fp16 有 11 位），
  // 但 bf16 本身相对原始 float 已有舍入 → 参考输入要按 bf16 舍入后的值重算。
  std::vector<__nv_bfloat16> qb(qkv_n), kb(qkv_n), vb(qkv_n);
  std::vector<__half> qh_b(qkv_n), kh_b(qkv_n), vh_b(qkv_n);
  for (size_t i = 0; i < qkv_n; ++i) {
    qb[i] = __float2bfloat16(qf[i]);
    kb[i] = __float2bfloat16(kf[i]);
    vb[i] = __float2bfloat16(vf[i]);
    qh_b[i] = __float2half(__bfloat162float(qb[i]));
    kh_b[i] = __float2half(__bfloat162float(kb[i]));
    vh_b[i] = __float2half(__bfloat162float(vb[i]));
  }
  __nv_bfloat16 *dbq, *dbk, *dbv, *dbo;
  CUDA_CHECK(cudaMalloc(&dbq, qkv_n * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dbk, qkv_n * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dbv, qkv_n * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dbo, qkv_n * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(dbq, qb.data(), qkv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbk, kb.data(), qkv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbv, vb.data(), qkv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dbo, 0, qkv_n * sizeof(__nv_bfloat16)));

  // bf16 路径的 dense 参考：输入 = fp16(bf16 值)
  CUDA_CHECK(cudaMemcpy(dq, qh_b.data(), qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, kh_b.data(), qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, vh_b.data(), qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
  dense_reference_kernel<<<static_cast<int>((rows * heads + threads - 1) / threads), threads, 0, stream>>>(
      dq, dk, dv, dref, rows, kv_rows, heads, d, scale);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(ref.data(), dref, qkv_n * sizeof(float), cudaMemcpyDeviceToHost));

  Args args;
  args.q = dbq;
  args.k = dbk;
  args.v = dbv;
  args.out = dbo;
  args.rows = rows;
  args.kv_rows = kv_rows;
  args.heads = heads;
  tela::attn::sol::run(args, csr, stream);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  {
    std::vector<__nv_bfloat16> got(qkv_n);
    CUDA_CHECK(cudaMemcpy(got.data(), dbo, qkv_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> gotf(qkv_n);
    for (size_t i = 0; i < qkv_n; ++i) gotf[i] = __bfloat162float(got[i]);
    const Metrics m = compare(gotf, ref);
    std::printf("  S=%-5d heads=%d  bf16 入口 : rel-L2 = %.6e  max-abs = %.6e  %s\n", rows, heads,
                m.rel_l2, m.max_abs, (m.rel_l2 < tol ? "PASS" : "FAIL"));
    if (!(m.rel_l2 < tol)) ok = false;
  }

  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(dref);
  cudaFree(d_bc);
  cudaFree(d_bo);
  cudaFree(d_cc);
  cudaFree(d_ci);
  cudaFree(dbq);
  cudaFree(dbk);
  cudaFree(dbv);
  cudaFree(dbo);
  return ok;
}

}  // namespace

int main() {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s  cc=%d.%d  smem=%zu\n", prop.name, prop.major, prop.minor,
              prop.sharedMemPerBlock);
  if (prop.major < 7) {
    std::printf("SKIP: 需要 sm_70 级别的设备\n");
    return 77;
  }

  const double tol = 1e-2;
  const int kHeads = 2;
  const int sizes[] = {256, 1024, 6154};

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  unsigned seed = 12345u;
  bool ok = true;
  for (int s : sizes) {
    std::printf("--- S = %d ---\n", s);
    if (!run_case(s, kHeads, seed, stream, tol)) ok = false;
  }

  cudaStreamDestroy(stream);
  std::printf("%s\n", ok ? "PASS: 全选稀疏 == dense" : "FAIL");
  return ok ? 0 : 1;
}
