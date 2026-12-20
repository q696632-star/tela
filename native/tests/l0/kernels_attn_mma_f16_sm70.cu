// ============================================================
// sm70 上游接线（PR3）—— 数值验证
//
// 判据：走**上游入口** `tela::attn::attend(args, plan, stream)`（Path::mma_f16）
//       的结果，与一份**独立写的** dense attention 参考对比。
//       rel-L2 < 1e-2（fp16 精度级别；PR1 实测的纯 fp16 路径是 2.7e-4 ~ 3.4e-4）。
//
// 覆盖三种输入形态：
//   A. 分离的 q/k/v（上游 Source::input == normed，不再做 norm/rope）
//   B. packed qkv + q_norm/k_norm + **单位旋转**的 rope
//      （单位旋转 = 上游 apply_norm_rope 的恒等映射；参考实现只需 RMS norm，
//        但它仍然校验了「rope 槽位索引」——索引错了就会取到非恒等的槽位）
//   C. packed qkv + q_norm/k_norm + 随机 rope
//      （参考实现里独立复刻 apply_norm_rope 的 cos/sin 分半与 partner 配对，R5）
//
// 三种形态都用**随机行置换**（Plan.order），校验「attention 行 ↔ engine 行」的
// 映射与回写时的行置换。
//
// 参考 attention 是本文件里独立写的 GPU kernel（fp32 online softmax，一个 warp
// 负责一个 (行, head)），与 FA2 内核没有任何共享代码。
//
// 编译目标：tela_attn_sm70（arch 70）+ attn.cu（上游接线）+ 本文件。
// 运行：需要 sm_70 设备（V100）。
// ============================================================

#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/sol/sol.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using tela::attn::Args;
using tela::attn::Plan;
using tela::attn::Path;

namespace {

#define CUDA_CHECK(x)                                                                            \
  do {                                                                                           \
    cudaError_t _e = (x);                                                                        \
    if (_e != cudaSuccess) {                                                                     \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__);        \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

constexpr int kHeadDim = 128;

}  // namespace

// ---------------------------------------------------------------------------
// 上游 dense / spark 路径的桩。
//
// 本测试只走 mma_f16 分支，但 attn.cu（上游接线）会引用这些符号；把它们放进
// 测试目标，就能在**不**编译整个 tela_kernels 的前提下测到真实的
// `attn::attend()` 分派（attn.cu 本身没有 device 代码，arch 70 可编）。
// 任何一个桩被误调用都会直接抛错 —— 不会出现「静默走错路径」。
// ---------------------------------------------------------------------------
namespace tela::attn {

namespace spark {
void run_spark_ordered(const Source&, const SparkArgs&, const std::int32_t*, void*, __nv_bfloat16*, Path,
                       cudaStream_t) {
  throw std::runtime_error("mma_f16 test: the Spark path must not be taken");
}
}  // namespace spark

std::size_t spark_bytes(int, int) { return 0; }
std::size_t reblock_bytes(int, int) { return 0; }
std::size_t dense_bytes(Path, int, int) { return 0; }
DenseOperands carve_dense(Path, void*, int, int) { return {}; }
Shape pick_shape(Path, const Device&) { return Shape{4, 2}; }

void prepare_dense(Path, const Source&, const std::int32_t*, int, int, const DenseOperands&, cudaStream_t) {
  throw std::runtime_error("mma_f16 test: prepare_dense must not be taken");
}

void run_dense(Path, const Source&, const std::int32_t*, int, int, const DenseOperands&, Shape, __nv_bfloat16*,
               cudaStream_t, int, int) {
  throw std::runtime_error("mma_f16 test: run_dense must not be taken");
}

}  // namespace tela::attn

namespace {

// ---- 独立写的 dense attention 参考（fp32 online softmax，一个 warp 一个 (行, head)）----
__global__ void ref_attention_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, float* __restrict__ out, int rows, int heads,
                                     int d, float scale) {
  const int idx = blockIdx.x;
  const int r = idx / heads;
  const int h = idx - r * heads;
  const int lane = threadIdx.x;
  const float* qp = q + (static_cast<size_t>(r) * heads + h) * d + 4 * lane;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m = -INFINITY, l = 0.f;
  for (int j = 0; j < rows; ++j) {
    const float* kp = k + (static_cast<size_t>(j) * heads + h) * d + 4 * lane;
    const float* vp = v + (static_cast<size_t>(j) * heads + h) * d + 4 * lane;
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) s += qp[c] * kp[c];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    s *= scale;
    const float m_new = fmaxf(m, s);
    const float corr = (m == -INFINITY) ? 0.f: __expf(m - m_new);
    const float p = __expf(s - m_new);
    l = l * corr + p;
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] = acc[c] * corr + p * vp[c];
    m = m_new;
  }
  float* op = out + (static_cast<size_t>(r) * heads + h) * d + 4 * lane;
#pragma unroll
  for (int c = 0; c < 4; ++c) op[c] = acc[c] / l;
}

// ---- 独立复刻上游 rows.cuh 的 apply_norm_rope（R5）----
//
// 上游是 warp 级实现：32 lane × 4 元素 = 128。
//   d = 4*lane + i
//   partner：d<48 → d+48；48<=d<96 → d-48；d>=96 → d（不参与 RoPE）
//   rope 的 bf16 偏移：d<48   → 16*(d/4) + 4*(d%4)
//                     48<=d<96→ 16*(d/4-12) + 4*(d%4) + 2
//   out[d]（d<48）    = rope[off]*n[d]     + rope[off+1]*n[d+48]
//   out[d]（48<=d<96）= rope[off]*n[d-48]  + rope[off+1]*n[d]
//   out[d]（d>=96）   = n[d]
//   n[d] = x[d] * rsqrt(sum(x^2)/128 + eps) * w[d]
void host_norm_rope(const float* x, const float* w, const float* rope_row, float eps, float* out) {
  double ss = 0.0;
  for (int d = 0; d < kHeadDim; ++d) ss += double(x[d]) * double(x[d]);
  const float r = 1.0f / std::sqrt(float(ss / double(kHeadDim)) + eps);
  float n[kHeadDim];
  for (int d = 0; d < kHeadDim; ++d) n[d] = x[d] * r * w[d];
  for (int d = 0; d < kHeadDim; ++d) {
    if (d >= 96) {
      out[d] = n[d];
      continue;
    }
    const int off = (d < 48) ? (16 * (d / 4) + 4 * (d % 4)) : (16 * (d / 4 - 12) + 4 * (d % 4) + 2);
    const int partner = (d < 48) ? (d + 48) : (d - 48);
    out[d] = (d < 48) ? (rope_row[off] * n[d] + rope_row[off + 1] * n[partner])
                       : (rope_row[off] * n[partner] + rope_row[off + 1] * n[d]);
  }
}

struct HostData {
  std::vector<float> q, k, v;  // [rows][heads][128]（原始 bf16 值转成 float）
  std::vector<float> q_norm, k_norm;
  std::vector<float> rope;  // [rows][192]
};

HostData make_data(int rows, int heads, bool random_rope, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  HostData d;
  const size_t n = size_t(rows) * heads * kHeadDim;
  d.q.resize(n);
  d.k.resize(n);
  d.v.resize(n);
  for (size_t i = 0; i < n; ++i) {
    d.q[i] = uni(rng);
    d.k[i] = uni(rng);
    d.v[i] = uni(rng);
  }
  d.q_norm.resize(size_t(heads) * kHeadDim);
  d.k_norm.resize(size_t(heads) * kHeadDim);
  for (size_t i = 0; i < d.q_norm.size(); ++i) {
    d.q_norm[i] = uni(rng);
    d.k_norm[i] = uni(rng);
  }
  // rope：每个 engine 行 192 个 bf16（96 个 uint32）。
  // 单位旋转：偶数 uint32 槽（bf16 偏移 ≡ 0 mod 4）= (1.0, 0.0)，
  //           奇数 uint32 槽（bf16 偏移 ≡ 2 mod 4）= (0.0, 1.0)。
  d.rope.resize(size_t(rows) * 192);
  for (int e = 0; e < rows; ++e) {
    for (int j = 0; j < 96; ++j) {
      const bool low_slot = (j % 2) == 0;
      float a = 0.f, b = 0.f;
      if (random_rope) {
        a = uni(rng);
        b = uni(rng);
      } else {
        a = low_slot ? 1.f : 0.f;
        b = low_slot ? 0.f : 1.f;
      }
      d.rope[size_t(e) * 192 + 2 * j] = a;
      d.rope[size_t(e) * 192 + 2 * j + 1] = b;
    }
  }
  return d;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double diff = double(a[i]) - double(b[i]);
    num += diff * diff;
    den += double(b[i]) * double(b[i]);
  }
  if (den <= 0.0) return num > 0.0 ? INFINITY : 0.0;
  return std::sqrt(num / den);
}

// 一个用例：形态 × 序列长度。
// 返回 rel-L2。
double run_case(const char* name, int rows, int heads, bool packed, bool random_rope, unsigned seed) {
  const size_t width = size_t(heads) * kHeadDim;
  const size_t n = size_t(rows) * width;
  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  const float eps = 1e-6f;

  HostData hd = make_data(rows, heads, random_rope, seed);

  // 行置换：上游 Plan.order 是按 (head, row) 索引的（dense.cu:491
  // `order[h * rows + r]`），不是单行的。建一份 heads*rows 的置换。
  std::vector<int> order(size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < rows; ++i) order[size_t(h) * rows + i] = i;
  {
    std::mt19937 rng(seed ^ 0x5eed);
    std::shuffle(order.begin(), order.end(), rng);
  }

  // 参考输入：packed 形态要先把 norm/rope 施加上去。
  std::vector<float> ref_q(n), ref_k(n), ref_v(n);
  if (packed) {
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
      const int e = order[size_t(h) * rows + r];
        const size_t base = (size_t(r) * heads + h) * kHeadDim;
        const size_t src = (size_t(e) * heads + h) * kHeadDim;
        host_norm_rope(&hd.q[src], &hd.q_norm[size_t(h) * kHeadDim], &hd.rope[size_t(e) * 192], eps, &ref_q[base]);
        host_norm_rope(&hd.k[src], &hd.k_norm[size_t(h) * kHeadDim], &hd.rope[size_t(e) * 192], eps, &ref_k[base]);
        for (int c = 0; c < kHeadDim; ++c) ref_v[base + c] = hd.v[src + c];
      }
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
      const int e = order[size_t(h) * rows + r];
        const size_t base = (size_t(r) * heads + h) * kHeadDim;
        const size_t src = (size_t(e) * heads + h) * kHeadDim;
        for (int c = 0; c < kHeadDim; ++c) {
          ref_q[base + c] = hd.q[src + c];
          ref_k[base + c] = hd.k[src + c];
          ref_v[base + c] = hd.v[src + c];
        }
      }
    }
  }

  // ---- 设备端输入 ----
  __nv_bfloat16* d_q = nullptr;
  __nv_bfloat16* d_k = nullptr;
  __nv_bfloat16* d_v = nullptr;
  __nv_bfloat16* d_qkv = nullptr;
  __nv_bfloat16* d_qnorm = nullptr;
  __nv_bfloat16* d_knorm = nullptr;
  __nv_bfloat16* d_rope = nullptr;
  __nv_bfloat16* d_out = nullptr;
  void* d_ws = nullptr;
  float* d_refq = nullptr;
  float* d_refk = nullptr;
  float* d_refv = nullptr;
  float* d_refout = nullptr;
  int* d_order = nullptr;

  auto to_bf16 = [](const std::vector<float>& src) {
    std::vector<__nv_bfloat16> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16(src[i]);
    return out;
  };

  if (packed) {
    // packed qkv：[row][3][heads][128]
    std::vector<__nv_bfloat16> qkv(size_t(rows) * 3 * width);
    for (int e = 0; e < rows; ++e) {
      for (int h = 0; h < heads; ++h) {
        for (int c = 0; c < kHeadDim; ++c) {
          const size_t src = (size_t(e) * heads + h) * kHeadDim + c;
          qkv[size_t(e) * 3 * width + h * kHeadDim + c] = __float2bfloat16(hd.q[src]);
          qkv[size_t(e) * 3 * width + width + h * kHeadDim + c] = __float2bfloat16(hd.k[src]);
          qkv[size_t(e) * 3 * width + 2 * width + h * kHeadDim + c] = __float2bfloat16(hd.v[src]);
        }
      }
    }
    CUDA_CHECK(cudaMalloc(&d_qkv, qkv.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_qkv, qkv.data(), qkv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    const auto qn = to_bf16(hd.q_norm);
    const auto kn = to_bf16(hd.k_norm);
    const auto rp = to_bf16(hd.rope);
    CUDA_CHECK(cudaMalloc(&d_qnorm, qn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_knorm, kn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rope, rp.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_qnorm, qn.data(), qn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knorm, kn.data(), kn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rope, rp.data(), rp.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  } else {
    const auto q = to_bf16(hd.q);
    const auto k = to_bf16(hd.k);
    const auto v = to_bf16(hd.v);
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, k.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, v.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, k.data(), k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, v.data(), v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }

  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(__nv_bfloat16)));
  const size_t ws_bytes = tela::attn::sol::sizes::total_bytes(rows, rows, heads);
  CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
  const size_t order_n = size_t(heads) * rows;
  CUDA_CHECK(cudaMalloc(&d_order, order_n * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_order, order.data(), order_n * sizeof(int), cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaMalloc(&d_refq, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_refk, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_refv, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_refout, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_refq, ref_q.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_refk, ref_k.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_refv, ref_v.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  // ---- 跑上游入口 ----
  Args args{};
  args.path = Path::mma_f16;
  args.rows = rows;
  args.heads = heads;
  args.eps = eps;
  args.out = d_out;
  args.workspace = d_ws;
  args.workspace_bytes = ws_bytes;
  if (packed) {
    args.qkv = d_qkv;
    args.q_norm = d_qnorm;
    args.k_norm = d_knorm;
    args.rope = d_rope;
  } else {
    args.q = d_q;
    args.k = d_k;
    args.v = d_v;
  }

  Plan plan{};
  plan.keys = tela::attn::Keys::all;
  plan.order = d_order;
  plan.rows.active_rows = rows;

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::attn::attend(args, plan, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaGetLastError());

  // ---- 参考 ----
  const int blocks = rows * heads;
  ref_attention_kernel<<<blocks, 32, 0, stream>>>(d_refq, d_refk, d_refv, d_refout, rows, heads, kHeadDim, scale);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaGetLastError());

  std::vector<__nv_bfloat16> got_bf(n);
  std::vector<float> got(n), want(n), ref_attn(n);
  CUDA_CHECK(cudaMemcpy(got_bf.data(), d_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ref_attn.data(), d_refout, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) got[i] = __bfloat162float(got_bf[i]);

  // 设备端写的是 engine 行号（= order[h*rows + r]，per-head），参考是 attention 行。
  // 逐 (head, row) 置换：want[order[h*rows+r] * width + h*128 + c] = ref_attn[r*width + h*128 + c]。
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const int e = order[size_t(h) * rows + r];
      const size_t dst_base = size_t(e) * width + size_t(h) * kHeadDim;
      const size_t src_base = size_t(r) * width + size_t(h) * kHeadDim;
      for (int c = 0; c < kHeadDim; ++c) {
        want[dst_base + c] = ref_attn[src_base + c];
      }
    }
  }
  const double err = rel_l2(got, want);

  std::printf("%-28s rows=%-6d heads=%-3d packed=%d random_rope=%d  rel-L2 = %.6e  %s\n", name, rows, heads,
              int(packed), int(random_rope), err, err < 1e-2 ? "PASS" : "FAIL");

  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_qkv);
  cudaFree(d_qnorm);
  cudaFree(d_knorm);
  cudaFree(d_rope);
  cudaFree(d_out);
  cudaFree(d_ws);
  cudaFree(d_refq);
  cudaFree(d_refk);
  cudaFree(d_refv);
  cudaFree(d_refout);
  cudaFree(d_order);
  cudaStreamDestroy(stream);
  return err;
}

}  // namespace

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  const int cc = prop.major * 10 + prop.minor;
  if (cc != 70) {
    std::printf("SKIP: needs compute capability 7.0 (V100), got %d.%d\n", prop.major, prop.minor);
    return 77;
  }
  std::printf("device: %s (cc %d.%d)\n", prop.name, prop.major, prop.minor);

  const int heads = 4;
  const int sizes[4] = {512, 1024, 2048, 8192};
  double worst = 0.0;
  bool ok = true;
  for (int s = 0; s < 4; ++s) {
    const int rows = sizes[s];
    const double e1 = run_case("A separate q/k/v", rows, heads, false, false, 1000u + unsigned(s));
    const double e2 = run_case("B packed + identity rope", rows, heads, true, false, 2000u + unsigned(s));
    const double e3 = run_case("C packed + random rope", rows, heads, true, true, 3000u + unsigned(s));
    worst = std::max(worst, std::max(e1, std::max(e2, e3)));
    if (!(e1 < 1e-2 && e2 < 1e-2 && e3 < 1e-2)) ok = false;
  }
  std::printf("worst rel-L2 = %.6e -> %s\n", worst, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
