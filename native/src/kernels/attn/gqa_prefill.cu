#include "kernels/attn/gqa_prefill.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::kernels {
namespace {

constexpr int k_gqa_d = 256;
constexpr int k_pf_nw = 4;
constexpr int k_pf_nt = k_pf_nw * 32;
constexpr int k_pf_br = k_pf_nw * 16;
constexpr int k_pf_bc = 32;
constexpr int k_pf_dch = k_gqa_d / 8;
constexpr float k_log2e = 1.4426950408889634074f;

struct GqaDenseSmem {
  static constexpr int k_q_off = 0;
  static constexpr int k_q_bytes = k_pf_br * k_gqa_d * 2;
  static constexpr int k_kv_off = k_q_off + k_q_bytes;
  static constexpr int k_kv_bytes = k_pf_bc * k_gqa_d * 2;
  static constexpr int k_bytes = k_kv_off + k_kv_bytes;
};

static_assert(GqaDenseSmem::k_bytes == 49152);
static_assert(GqaDenseSmem::k_q_bytes == k_pf_nw * 8 * k_gqa_d * 4);

__device__ __forceinline__ void stage_bf16_kv_tile(uint16_t* dst, const uint16_t* __restrict__ ptr,
                                                   int kv_heads, int g, int j0, int kv_end, int tid) {
#pragma unroll
  for (int u = 0; u < (k_pf_bc * k_pf_dch) / k_pf_nt; ++u) {
    const int id = tid + u * k_pf_nt;
    const int row = id >> 5;
    const int c = id & 31;
    const int j = j0 + row;
    const int bytes = (j < kv_end) ? 16 : 0;
    const int j_clamped = j < kv_end ? j : (kv_end - 1);
    const uint16_t* const src =
        ptr + (static_cast<std::size_t>(j_clamped) * kv_heads + g) * k_gqa_d + c * 8;
    cp_async16(dst + swizzle_chunk<k_pf_dch>(row, c), src, bytes);
  }
  cp_async_commit();
}

template <bool Swa>
__global__ void __launch_bounds__(k_pf_nt, 2)
dense_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                const uint16_t* __restrict__ v, int q_heads, int kv_heads, int tokens, int pos0,
                int kv_len, float scale_log2e, bool causal, int window_size, float inv_softcap,
                float softcap_log2e, uint16_t* __restrict__ out) {
  using S = GqaDenseSmem;
  extern __shared__ __align__(128) char smc[];
  if constexpr (!Swa) (void)window_size;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int g = static_cast<int>(blockIdx.y);
  const int gqa = q_heads / kv_heads;
  const int rows = tokens * gqa;
  const int bx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                        : static_cast<int>(blockIdx.x);
  const int r0 = bx * k_pf_br;

  auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
  auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);

#pragma unroll
  for (int u = 0; u < (k_pf_br * k_pf_dch) / k_pf_nt; ++u) {
    const int id = tid + u * k_pf_nt;
    const int r = id >> 5;
    const int c = id & 31;
    const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
    const int t = row_idx / gqa;
    const int h = g * gqa + (row_idx - t * gqa);
    cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, c),
               q + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d + c * 8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int row_hi = r0 + k_pf_br - 1 < rows ? (r0 + k_pf_br - 1) : (rows - 1);
  const int qpos_cta_min = pos0 + r0 / gqa;
  const int qpos_cta_max = pos0 + row_hi / gqa;
  const int kv_cta_end = causal ? min(qpos_cta_max + 1, kv_len)
                                : (Swa ? min(qpos_cta_max + window_size, kv_len) : kv_len);
  const int j0_start = Swa ? max(0, (qpos_cta_min - window_size + 1) & ~(k_pf_bc - 1)) : 0;

  int qpos[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
    qpos[r] = pos0 + row_idx / gqa;
  }

  // Keep Q in SMEM so O[32][4] (128 regs) fits within 255 regs/thread with 0 spills at D=256.
  float o[k_gqa_d / 8][4];
#pragma unroll
  for (int dt = 0; dt < k_gqa_d / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};

  auto apply_score = [&](float raw) -> float {
    if (inv_softcap > 0.0f) return softcap_log2e * tanhf(raw * inv_softcap);
    return raw * scale_log2e;
  };

#pragma unroll 1
  for (int j0 = j0_start; j0 < kv_cta_end; j0 += k_pf_bc) {
    stage_bf16_kv_tile(s_kv, k, kv_heads, g, j0, kv_cta_end, tid);
    cp_async_wait<0>();
    __syncthreads();

    float sc[k_pf_bc / 8][4];
#pragma unroll
    for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
    }
#pragma unroll 2
    for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
      uint32_t qa[4];
      ldmatrix_x4(qa, s_q + swizzle_chunk<k_pf_dch>(warp * 16 + (lane & 15),
                                                    kk * 2 + (lane >> 4)));
      uint32_t kb[2][4];
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_pf_dch>(
                                       np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                       kk * 2 + ((lane >> 3) & 1)));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        mma_m16n8k16_bf16(sc[2 * np], qa, kb[np][0], kb[np][1]);
        mma_m16n8k16_bf16(sc[2 * np + 1], qa, kb[np][2], kb[np][3]);
      }
    }
    __syncthreads();

    stage_bf16_kv_tile(s_kv, v, kv_heads, g, j0, kv_cta_end, tid);

    float rmax[2] = {m[0], m[1]};
    const bool need_mask = (j0 + k_pf_bc > kv_len) ||
                           (causal && (j0 + k_pf_bc - 1 > qpos_cta_min)) ||
                           (Swa && (j0 <= qpos_cta_max - window_size)) ||
                           (!causal && Swa && (j0 + k_pf_bc - 1 >= qpos_cta_min + window_size));
    if (!need_mask) {
#pragma unroll
      for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x = apply_score(sc[nt][e]);
          sc[nt][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = e >> 1;
          const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
          const bool ok =
              (k_tok < kv_len) && (!causal || k_tok <= qpos[r]) &&
              (!Swa || (k_tok > qpos[r] - window_size && (causal || k_tok < qpos[r] + window_size)));
          const float x = ok ? apply_score(sc[nt][e]) : -INFINITY;
          sc[nt][e] = x;
          rmax[r] = fmaxf(rmax[r], x);
        }
      }
    }

    float mref[2];
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
      mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
      alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
      m[r] = rmax[r];
      l[r] *= alpha[r];
    }
    if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
      for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
        o[dt][0] *= alpha[0];
        o[dt][1] *= alpha[0];
        o[dt][2] *= alpha[1];
        o[dt][3] *= alpha[1];
      }
    }

    uint32_t pa[k_pf_bc / 16][4];
#pragma unroll
    for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
      const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
      const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
      const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
      const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
      const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
      const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
      const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
      const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
      l[0] += p00 + p01 + p10 + p11;
      l[1] += p02 + p03 + p12 + p13;
      pa[kk][0] = pack_bf16x2(p00, p01);
      pa[kk][1] = pack_bf16x2(p02, p03);
      pa[kk][2] = pack_bf16x2(p10, p11);
      pa[kk][3] = pack_bf16x2(p12, p13);
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
#pragma unroll
      for (int dp = 0; dp < k_gqa_d / 16; ++dp) {
        uint32_t vb[4];
        ldmatrix_x4_trans(
            vb, s_kv + swizzle_chunk<k_pf_dch>(
                           kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                           dp * 2 + (lane >> 4)));
        mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
        mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  float inv_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
    inv_l[r] = l[r] > 0.0f ? __fdividef(1.0f, l[r]) : 0.0f;
  }

  auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_gqa_d;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
      s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
      s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
    }
    __syncwarp();
    for (int rr = 0; rr < 8; ++rr) {
      const int row_idx = r0 + warp * 16 + r * 8 + rr;
      if (row_idx >= rows) break;
      const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
      const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 4 * lane);
      const float4 f1 = *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 128 + 4 * lane);
      const int t = row_idx / gqa;
      const int h = g * gqa + (row_idx - t * gqa);
      uint16_t* const out_ptr = out + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d;
      store_bf16x4(out_ptr + 4 * lane, f0.x * inv_l_row, f0.y * inv_l_row, f0.z * inv_l_row, f0.w * inv_l_row);
      store_bf16x4(out_ptr + 128 + 4 * lane, f1.x * inv_l_row, f1.y * inv_l_row, f1.z * inv_l_row,
                   f1.w * inv_l_row);
    }
    __syncwarp();
  }
}

template <bool Swa>
void launch_dense(const GqaPrefill& a, float scale_log2e, float inv_softcap, float softcap_log2e,
                  cudaStream_t stream) {
  configure_smem<dense_tc_kernel<Swa>, true>(GqaDenseSmem::k_bytes);
  const int gqa = a.q_heads / a.kv_heads;
  const int rows = a.tokens * gqa;
  const dim3 grid(blocks_for(static_cast<std::size_t>(rows), k_pf_br),
                  static_cast<unsigned>(a.kv_heads));
  dense_tc_kernel<Swa><<<grid, k_pf_nt, GqaDenseSmem::k_bytes, stream>>>(
      reinterpret_cast<const uint16_t*>(a.q), reinterpret_cast<const uint16_t*>(a.k),
      reinterpret_cast<const uint16_t*>(a.v), a.q_heads, a.kv_heads, a.tokens, a.pos0, a.kv_len,
      scale_log2e, a.causal, a.window_size, inv_softcap, softcap_log2e, reinterpret_cast<uint16_t*>(a.out));
  CUDA_CHECK(cudaGetLastError());
}

}

void gqa_prefill(const GqaPrefill& a, cudaStream_t stream) {
  TELA_CHECK(a.tokens > 0 && a.kv_len > 0, "gqa_prefill: tokens and kv_len must be positive");
  TELA_CHECK(a.pos0 >= 0, "gqa_prefill: negative pos0");
  TELA_CHECK(a.head_dim == k_gqa_d, "gqa_prefill: head_dim must be 256");
  TELA_CHECK(a.q_heads > 0 && a.kv_heads > 0 && (a.q_heads % a.kv_heads) == 0,
           "gqa_prefill: invalid q_heads/kv_heads");
  TELA_CHECK(a.q != nullptr && a.k != nullptr && a.v != nullptr && a.out != nullptr,
           "gqa_prefill: null q, k, v or out pointer");
  TELA_CHECK(is_aligned16(a.q) && is_aligned16(a.k) && is_aligned16(a.v) && is_aligned8(a.out),
           "gqa_prefill: q/k/v must be 16-byte aligned and out must be 8-byte aligned");
  TELA_CHECK(a.window_size >= 0, "gqa_prefill: negative window_size");
  TELA_CHECK(a.softcap == 0.f || (std::isfinite(a.softcap) && a.softcap > 0.f),
           "gqa_prefill: softcap must be 0 or finite positive");
  TELA_CHECK(a.attn_scale == 0.f || (std::isfinite(a.attn_scale) && a.attn_scale > 0.f),
           "gqa_prefill: attn_scale must be 0 or finite positive");
  const std::size_t q_bytes =
      static_cast<std::size_t>(a.tokens) * a.q_heads * k_gqa_d * sizeof(__nv_bfloat16);
  const std::size_t kv_bytes =
      static_cast<std::size_t>(a.kv_len) * a.kv_heads * k_gqa_d * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(a.out, q_bytes, a.q, q_bytes) && !overlaps(a.out, q_bytes, a.k, kv_bytes) &&
               !overlaps(a.out, q_bytes, a.v, kv_bytes),
           "gqa_prefill: out overlaps q, k, or v");

  const bool swa = a.window_size > 0;
  const bool softcap = a.softcap > 0.f;
  const float attn_scale =
      a.attn_scale > 0.f ? a.attn_scale : (1.f / std::sqrt(static_cast<float>(k_gqa_d)));
  const float scale_log2e = attn_scale * k_log2e;
  const float inv_softcap = softcap ? (attn_scale / a.softcap) : 0.f;
  const float softcap_log2e = softcap ? (a.softcap * k_log2e) : 0.f;

  dispatch_bool(swa, [&](auto s_tag) {
    launch_dense<s_tag.value>(a, scale_log2e, inv_softcap, softcap_log2e, stream);
  });
}

}
