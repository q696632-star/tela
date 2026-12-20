#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace tela::attn {
namespace {

constexpr int k_bytes = tile * head_dim;
constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

using namespace tela::attn::ptx;

struct PvF16 {
  static constexpr float pv_tau = -11.0f, limit = 32768.f;
  static constexpr int v_bytes = tile * head_dim * 2;
  static constexpr bool has_tile_v = false, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return swizzle_xor8(tid >> 4, tid & 15, 256); }

  __device__ static void accumulate_packed(const uint32_t (&a)[4][4], uint32_t v, int lane, float (&o)[16][4]) {
    const int key = ((lane >> 3) & 1) * 8 + (lane & 7), half = lane >> 4;
    uint32_t b[2][4];
    ldsm4_t(b[0], v + swizzle_xor8(key, half, 256));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int cur = dp & 1, nxt = cur ^ 1;
        if (dp + 1 < 8)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * kk + key, 2 * (dp + 1) + half, 256));
        else if (kk + 1 < 4)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * (kk + 1) + key, half, 256));
        mma_f16(o[2 * dp], a[kk], b[cur][0], b[cur][1]);
        mma_f16(o[2 * dp + 1], a[kk], b[cur][2], b[cur][3]);
      }
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f, 1.f); }
};

struct PvFp8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr int f16_flush_tiles = 4;
  static constexpr float slack = 0.0f, shift = 8.0f, pv_tau = -11.0f;
  static constexpr bool has_tile_v = false, has_f16_buf = true;

  __device__ static uint32_t v_dst(int tid) { return swizzle64(tid >> 2, tid & 3); }

  __device__ static void pack_half0(const float (&t)[8][4], const float (&qs)[2], float ref0, float ref1,
                                    uint32_t (&pa)[4], float (&sum)[2]) {
    {
      const float v00 = ex2(fmaf(t[0][0], qs[0], ref0)), v01 = ex2(fmaf(t[0][1], qs[0], ref0));
      const float v10 = ex2(fmaf(t[1][0], qs[0], ref0)), v11 = ex2(fmaf(t[1][1], qs[0], ref0));
      pa[0] = pack_e4m3(v00, v01, v10, v11);
      float s = (v00 + v01) + (v10 + v11);
      const float v20 = ex2(fmaf(t[2][0], qs[0], ref0)), v21 = ex2(fmaf(t[2][1], qs[0], ref0));
      const float v30 = ex2(fmaf(t[3][0], qs[0], ref0)), v31 = ex2(fmaf(t[3][1], qs[0], ref0));
      pa[2] = pack_e4m3(v20, v21, v30, v31);
      s += v20 + v21;
      s += v30 + v31;
      sum[0] = s;
    }
    {
      const float v02 = ex2(fmaf(t[0][2], qs[1], ref1)), v03 = ex2(fmaf(t[0][3], qs[1], ref1));
      const float v12 = ex2(fmaf(t[1][2], qs[1], ref1)), v13 = ex2(fmaf(t[1][3], qs[1], ref1));
      pa[1] = pack_e4m3(v02, v03, v12, v13);
      float s = (v02 + v03) + (v12 + v13);
      const float v22 = ex2(fmaf(t[2][2], qs[1], ref1)), v23 = ex2(fmaf(t[2][3], qs[1], ref1));
      const float v32 = ex2(fmaf(t[3][2], qs[1], ref1)), v33 = ex2(fmaf(t[3][3], qs[1], ref1));
      pa[3] = pack_e4m3(v22, v23, v32, v33);
      s += v22 + v23;
      s += v32 + v33;
      sum[1] = s;
    }
  }

  // Batched FP16-acc PV (flushed to FP32 every 4 tiles, bit-exact with baseline) with 16x double-buffered ldsm4
  // and pa1 ex2 interleaved into pa0 QMMAs.
  __device__ static void softmax_pv(const float (&t)[8][4], const float (&qs)[2], const float (&m)[2], uint32_t v,
                                    int lane, float (&l)[2], uint32_t (&o16)[16][2]) {
    const float ref0 = shift - m[0], ref1 = shift - m[1];
    const uint32_t v_lo = v + swizzle64(lane & 7, (lane >> 3) & 1) + uint32_t((lane >> 4) * 8 * tile);
    const uint32_t v_hi = v_lo ^ 32u;
    uint32_t pa0[4], pa1[4];
    float sum[2];
    pack_half0(t, qs, ref0, ref1, pa0, sum);
    uint32_t b[2][4];
    ldsm4(b[0], v_lo);
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ldsm4(b[cur ^ 1], v_lo + uint32_t((dp + 1) * 16 * tile));
      else ldsm4(b[cur ^ 1], v_hi);
      mma_e4m3_f16(o16[2 * dp], pa0, b[cur][0], b[cur][1]);
      if (dp == 0) {
        const float v0 = ex2(fmaf(t[4][0], qs[0], ref0)), v1 = ex2(fmaf(t[4][1], qs[0], ref0));
        const float v2 = ex2(fmaf(t[5][0], qs[0], ref0)), v3 = ex2(fmaf(t[5][1], qs[0], ref0));
        sum[0] += v0 + v1;
        sum[0] += v2 + v3;
        pa1[0] = pack_e4m3(v0, v1, v2, v3);
        const float w0 = ex2(fmaf(t[4][2], qs[1], ref1)), w1 = ex2(fmaf(t[4][3], qs[1], ref1));
        const float w2 = ex2(fmaf(t[5][2], qs[1], ref1)), w3 = ex2(fmaf(t[5][3], qs[1], ref1));
        sum[1] += w0 + w1;
        sum[1] += w2 + w3;
        pa1[1] = pack_e4m3(w0, w1, w2, w3);
      } else if (dp == 2) {
        const float v0 = ex2(fmaf(t[6][0], qs[0], ref0)), v1 = ex2(fmaf(t[6][1], qs[0], ref0));
        const float v2 = ex2(fmaf(t[7][0], qs[0], ref0)), v3 = ex2(fmaf(t[7][1], qs[0], ref0));
        sum[0] += v0 + v1;
        sum[0] += v2 + v3;
        pa1[2] = pack_e4m3(v0, v1, v2, v3);
        const float w0 = ex2(fmaf(t[6][2], qs[1], ref1)), w1 = ex2(fmaf(t[6][3], qs[1], ref1));
        const float w2 = ex2(fmaf(t[7][2], qs[1], ref1)), w3 = ex2(fmaf(t[7][3], qs[1], ref1));
        sum[1] += w0 + w1;
        sum[1] += w2 + w3;
        pa1[3] = pack_e4m3(w0, w1, w2, w3);
      }
      mma_e4m3_f16(o16[2 * dp + 1], pa0, b[cur][2], b[cur][3]);
    }
    l[0] += sum[0];
    l[1] += sum[1];
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ldsm4(b[cur ^ 1], v_hi + uint32_t((dp + 1) * 16 * tile));
      mma_e4m3_f16(o16[2 * dp], pa1, b[cur][0], b[cur][1]);
      mma_e4m3_f16(o16[2 * dp + 1], pa1, b[cur][2], b[cur][3]);
    }
  }

  __device__ static float2 v_scale2(const DenseOperands& ops, int h, int dim) {
    return *reinterpret_cast<const float2*>(ops.v_scale + h * head_dim + dim);
  }
};

struct PvInt8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr float shift = 7.99435344f, pv_tau = -12.5f;
  static constexpr bool has_tile_v = true, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return PvFp8::v_dst(tid); }

  __device__ static void pack_softmax(const float (&t)[8][4], const float (&qs)[2], const float (&ref)[2],
                                      uint32_t (&pa)[2][4], unsigned (&sum)[2]) {
    const float r0 = shift - ref[0], r1 = shift - ref[1];
    sum[0] = sum[1] = 0u;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int n = 4 * kk;
      pa[kk][0] = pack_u8(ex2(fmaf(t[n][0], qs[0], r0)), ex2(fmaf(t[n][1], qs[0], r0)),
                          ex2(fmaf(t[n + 1][0], qs[0], r0)), ex2(fmaf(t[n + 1][1], qs[0], r0)));
      pa[kk][1] = pack_u8(ex2(fmaf(t[n][2], qs[1], r1)), ex2(fmaf(t[n][3], qs[1], r1)),
                          ex2(fmaf(t[n + 1][2], qs[1], r1)), ex2(fmaf(t[n + 1][3], qs[1], r1)));
      pa[kk][2] = pack_u8(ex2(fmaf(t[n + 2][0], qs[0], r0)), ex2(fmaf(t[n + 2][1], qs[0], r0)),
                          ex2(fmaf(t[n + 3][0], qs[0], r0)), ex2(fmaf(t[n + 3][1], qs[0], r0)));
      pa[kk][3] = pack_u8(ex2(fmaf(t[n + 2][2], qs[1], r1)), ex2(fmaf(t[n + 2][3], qs[1], r1)),
                          ex2(fmaf(t[n + 3][2], qs[1], r1)), ex2(fmaf(t[n + 3][3], qs[1], r1)));
      sum[0] = __dp4a(pa[kk][0], 0x01010101u, __dp4a(pa[kk][2], 0x01010101u, sum[0]));
      sum[1] = __dp4a(pa[kk][1], 0x01010101u, __dp4a(pa[kk][3], 0x01010101u, sum[1]));
    }
  }

  __device__ static void pv_accum(const uint32_t (&pa)[2][4], uint32_t v, const float* vpeak, int lane,
                                  const float (&alpha)[2], float (&o)[16][4]) {
    const uint32_t v0 = v + swizzle64(lane & 7, lane >> 3);
    const int vp_off = 2 * (lane & 3);
    uint32_t b0[4], b1[4];
    ldsm4(b0, v0);
#pragma unroll
    for (int np = 0; np < 8; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      ldsm4(b1, v0 + uint32_t(nt1 * 8 * tile));
      int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
      mma_u8s8(d0, pa[0], b0[0], b0[1]);
      mma_u8s8(d1, pa[0], b1[0], b1[1]);
      mma_u8s8(d0, pa[1], b0[2], b0[3]);
      if (np + 1 < 8) ldsm4(b0, v0 + uint32_t((nt0 + 2) * 8 * tile));
      mma_u8s8(d1, pa[1], b1[2], b1[3]);
      const float2 u0 = *reinterpret_cast<const float2*>(vpeak + nt0 * 8 + vp_off);
      const float2 u1 = *reinterpret_cast<const float2*>(vpeak + nt1 * 8 + vp_off);
      const float bx0 = -k_i2f_bias * u0.x, by0 = -k_i2f_bias * u0.y;
      const float bx1 = -k_i2f_bias * u1.x, by1 = -k_i2f_bias * u1.y;
      o[nt0][0] = fmaf(o[nt0][0], alpha[0], fmaf(s32_to_f32_biased(d0[0]), u0.x, bx0));
      o[nt0][1] = fmaf(o[nt0][1], alpha[0], fmaf(s32_to_f32_biased(d0[1]), u0.y, by0));
      o[nt0][2] = fmaf(o[nt0][2], alpha[1], fmaf(s32_to_f32_biased(d0[2]), u0.x, bx0));
      o[nt0][3] = fmaf(o[nt0][3], alpha[1], fmaf(s32_to_f32_biased(d0[3]), u0.y, by0));
      o[nt1][0] = fmaf(o[nt1][0], alpha[0], fmaf(s32_to_f32_biased(d1[0]), u1.x, bx1));
      o[nt1][1] = fmaf(o[nt1][1], alpha[0], fmaf(s32_to_f32_biased(d1[1]), u1.y, by1));
      o[nt1][2] = fmaf(o[nt1][2], alpha[1], fmaf(s32_to_f32_biased(d1[2]), u1.x, bx1));
      o[nt1][3] = fmaf(o[nt1][3], alpha[1], fmaf(s32_to_f32_biased(d1[3]), u1.y, by1));
    }
  }

  __device__ static void pv_accum_lean(const float (&t)[8][4], const float (&qs)[2], const float (&ref)[2], uint32_t v,
                                       const float* vpeak, int lane, const float (&alpha)[2], float (&l)[2],
                                       float (&o)[16][4]) {
    const float r0 = shift - ref[0], r1 = shift - ref[1];
    uint32_t pa0[4], pa1[4];
    pa0[0] = pack_u8(ex2(fmaf(t[0][0], qs[0], r0)), ex2(fmaf(t[0][1], qs[0], r0)),
                     ex2(fmaf(t[1][0], qs[0], r0)), ex2(fmaf(t[1][1], qs[0], r0)));
    pa0[1] = pack_u8(ex2(fmaf(t[0][2], qs[1], r1)), ex2(fmaf(t[0][3], qs[1], r1)),
                     ex2(fmaf(t[1][2], qs[1], r1)), ex2(fmaf(t[1][3], qs[1], r1)));
    pa0[2] = pack_u8(ex2(fmaf(t[2][0], qs[0], r0)), ex2(fmaf(t[2][1], qs[0], r0)),
                     ex2(fmaf(t[3][0], qs[0], r0)), ex2(fmaf(t[3][1], qs[0], r0)));
    pa0[3] = pack_u8(ex2(fmaf(t[2][2], qs[1], r1)), ex2(fmaf(t[2][3], qs[1], r1)),
                     ex2(fmaf(t[3][2], qs[1], r1)), ex2(fmaf(t[3][3], qs[1], r1)));
    pa1[0] = pack_u8(ex2(fmaf(t[4][0], qs[0], r0)), ex2(fmaf(t[4][1], qs[0], r0)),
                     ex2(fmaf(t[5][0], qs[0], r0)), ex2(fmaf(t[5][1], qs[0], r0)));
    pa1[1] = pack_u8(ex2(fmaf(t[4][2], qs[1], r1)), ex2(fmaf(t[4][3], qs[1], r1)),
                     ex2(fmaf(t[5][2], qs[1], r1)), ex2(fmaf(t[5][3], qs[1], r1)));
    pa1[2] = pack_u8(ex2(fmaf(t[6][0], qs[0], r0)), ex2(fmaf(t[6][1], qs[0], r0)),
                     ex2(fmaf(t[7][0], qs[0], r0)), ex2(fmaf(t[7][1], qs[0], r0)));
    pa1[3] = pack_u8(ex2(fmaf(t[6][2], qs[1], r1)), ex2(fmaf(t[6][3], qs[1], r1)),
                     ex2(fmaf(t[7][2], qs[1], r1)), ex2(fmaf(t[7][3], qs[1], r1)));
    unsigned s0 = __dp4a(pa0[0], 0x01010101u, __dp4a(pa0[2], 0x01010101u, 0u));
    unsigned s1 = __dp4a(pa0[1], 0x01010101u, __dp4a(pa0[3], 0x01010101u, 0u));
    s0 = __dp4a(pa1[0], 0x01010101u, __dp4a(pa1[2], 0x01010101u, s0));
    s1 = __dp4a(pa1[1], 0x01010101u, __dp4a(pa1[3], 0x01010101u, s1));
    l[0] = fmaf(l[0], alpha[0], float(s0));
    l[1] = fmaf(l[1], alpha[1], float(s1));
    const uint32_t v_lo = v + swizzle64(lane & 7, (lane >> 3) & 1);
    const uint32_t v_hi = v_lo ^ 32u;
    const int vp_off = 2 * (lane & 3);
    uint32_t b0[2], b1[2];
    ldsm2(b0, v_lo);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      int d[4] = {0, 0, 0, 0};
      ldsm2(b1, v_hi + uint32_t(nt * 8 * tile));
      mma_u8s8(d, pa0, b0[0], b0[1]);
      if (nt + 1 < 16) ldsm2(b0, v_lo + uint32_t((nt + 1) * 8 * tile));
      mma_u8s8(d, pa1, b1[0], b1[1]);
      const float2 u = *reinterpret_cast<const float2*>(vpeak + nt * 8 + vp_off);
      o[nt][0] = fmaf(o[nt][0], alpha[0], (s32_to_f32_biased(d[0]) - k_i2f_bias) * u.x);
      o[nt][1] = fmaf(o[nt][1], alpha[0], (s32_to_f32_biased(d[1]) - k_i2f_bias) * u.y);
      o[nt][2] = fmaf(o[nt][2], alpha[1], (s32_to_f32_biased(d[2]) - k_i2f_bias) * u.x);
      o[nt][3] = fmaf(o[nt][3], alpha[1], (s32_to_f32_biased(d[3]) - k_i2f_bias) * u.y);
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f / 127.f, 1.f / 127.f); }
};

template <class Pv, int stages>
struct Smem {
  static constexpr int stage = k_bytes + Pv::v_bytes;
  static constexpr int scales = stages * stage;
  static constexpr int per_stage = tile * 8 + (Pv::has_tile_v ? head_dim * 4 : 0);
  static constexpr int bytes = scales + stages * per_stage;
  static constexpr int total_bytes = bytes + (std::is_same_v<Pv, PvFp8> ? 16 : 0);
};

template <class Pv, int warps, int stages>
constexpr int min_ctas = (2 * (Smem<Pv, stages>::total_bytes + 1024) <= 100 * 1024 && 2 * warps <= 8) ? 2 : 1;

struct Params {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads, out_heads;
  __nv_bfloat16* out;
  float pv_tau;
  float pv_eps;
  bool reverse_kv;
  std::uint32_t* tile_counter;
  int q_blocks;
  int total_tiles;
  tela::kernels::FastDiv q_blocks_div;
};

// 4-wide K-outer QK MMA with double-buffered ldsm4 for PvFp8 (8 independent IMMAs per kp, zero RAW stalls, 0 spills).
__device__ __forceinline__ void scores_and_scale_fp8(uint32_t kt, uint32_t ks_s, const uint32_t (&qa)[4][4], int lane,
                                                     float (&t)[8][4], float (&top)[2]) {
  const uint32_t ks_lane = ks_s + uint32_t(16 * (lane & 3));
  const int r = lane & 7, col = lane >> 3;
  top[0] = top[1] = -3e38f;
  uint32_t b[2][4];
  ldsm4(b[0], kt + swizzle_xor8(r, col, head_dim));
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int base_n = grp * 4;
    int s[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ldsm4(b[cur ^ 1], kt + swizzle_xor8((base_n + n + 1) * 8 + r, col, head_dim));
      else ldsm4(b[cur ^ 1], kt + swizzle_xor8(base_n * 8 + r, 4 + col, head_dim));
      mma_s8(s[n], qa[0], b[cur][0], b[cur][1]);
      mma_s8(s[n], qa[1], b[cur][2], b[cur][3]);
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ldsm4(b[cur ^ 1], kt + swizzle_xor8((base_n + n + 1) * 8 + r, 4 + col, head_dim));
      else if (grp == 0) ldsm4(b[cur ^ 1], kt + swizzle_xor8(4 * 8 + r, col, head_dim));
      mma_s8(s[n], qa[2], b[cur][0], b[cur][1]);
      mma_s8(s[n], qa[3], b[cur][2], b[cur][3]);
      float4 kq;
      asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
          : "=f"(kq.x), "=f"(kq.y), "=f"(kq.z), "=f"(kq.w)
          : "r"(ks_lane + uint32_t((base_n + n) * 64)));
      t[base_n + n][0] = fmaf(s32_to_f32_biased(s[n][0]), kq.x, kq.y);
      t[base_n + n][1] = fmaf(s32_to_f32_biased(s[n][1]), kq.z, kq.w);
      t[base_n + n][2] = fmaf(s32_to_f32_biased(s[n][2]), kq.x, kq.y);
      t[base_n + n][3] = fmaf(s32_to_f32_biased(s[n][3]), kq.z, kq.w);
      top[0] = fmaxf(top[0], fmaxf(t[base_n + n][0], t[base_n + n][1]));
      top[1] = fmaxf(top[1], fmaxf(t[base_n + n][2], t[base_n + n][3]));
    }
  }
}

template <bool PairQk>
__device__ __forceinline__ void scores_and_scale(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4], int lane,
                                                 float (&t)[8][4], float (&top)[2]) {
  const int c = 2 * (lane & 3), r = lane & 7, col = lane >> 3;
  top[0] = top[1] = -3e38f;
  if constexpr (PairQk) {
    uint32_t b0[4], b1[4];
    ldsm4(b0, kt + swizzle_xor8(r, col, head_dim));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      int s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
      ldsm4(b1, kt + swizzle_xor8(nt1 * 8 + r, col, head_dim));
      mma_s8(s0, qa[0], b0[0], b0[1]);
      mma_s8(s1, qa[0], b1[0], b1[1]);
      mma_s8(s0, qa[1], b0[2], b0[3]);
      ldsm4(b0, kt + swizzle_xor8(nt0 * 8 + r, 4 + col, head_dim));
      mma_s8(s1, qa[1], b1[2], b1[3]);
      ldsm4(b1, kt + swizzle_xor8(nt1 * 8 + r, 4 + col, head_dim));
      mma_s8(s0, qa[2], b0[0], b0[1]);
      mma_s8(s1, qa[2], b1[0], b1[1]);
      mma_s8(s0, qa[3], b0[2], b0[3]);
      if (np + 1 < 4) ldsm4(b0, kt + swizzle_xor8((nt0 + 2) * 8 + r, col, head_dim));
      mma_s8(s1, qa[3], b1[2], b1[3]);
      const float4 kq0 = *reinterpret_cast<const float4*>(ks + nt0 * 8 + c);
      const float4 kq1 = *reinterpret_cast<const float4*>(ks + nt1 * 8 + c);
      t[nt0][0] = fmaf(s32_to_f32_biased(s0[0]), kq0.x, kq0.y);
      t[nt0][1] = fmaf(s32_to_f32_biased(s0[1]), kq0.z, kq0.w);
      t[nt0][2] = fmaf(s32_to_f32_biased(s0[2]), kq0.x, kq0.y);
      t[nt0][3] = fmaf(s32_to_f32_biased(s0[3]), kq0.z, kq0.w);
      t[nt1][0] = fmaf(s32_to_f32_biased(s1[0]), kq1.x, kq1.y);
      t[nt1][1] = fmaf(s32_to_f32_biased(s1[1]), kq1.z, kq1.w);
      t[nt1][2] = fmaf(s32_to_f32_biased(s1[2]), kq1.x, kq1.y);
      t[nt1][3] = fmaf(s32_to_f32_biased(s1[3]), kq1.z, kq1.w);
      top[0] = fmaxf(top[0], fmaxf(fmaxf(t[nt0][0], t[nt0][1]), fmaxf(t[nt1][0], t[nt1][1])));
      top[1] = fmaxf(top[1], fmaxf(fmaxf(t[nt0][2], t[nt0][3]), fmaxf(t[nt1][2], t[nt1][3])));
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int s[4] = {0, 0, 0, 0};
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b[4];
        ldsm4(b, kt + swizzle_xor8(nt * 8 + r, 4 * kp + col, head_dim));
        mma_s8(s, qa[2 * kp], b[0], b[1]);
        mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
      }
      const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
      t[nt][0] = fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y);
      t[nt][1] = fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w);
      t[nt][2] = fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y);
      t[nt][3] = fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w);
      top[0] = fmaxf(top[0], fmaxf(t[nt][0], t[nt][1]));
      top[1] = fmaxf(top[1], fmaxf(t[nt][2], t[nt][3]));
    }
  }
}

__device__ __forceinline__ void scores_ex2_pack_f16(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                    const float (&qs)[2], const float (&m)[2], int lane,
                                                    uint32_t (&a)[4][4], float (&sum)[2]) {
  const int c = 2 * (lane & 3);
  const float ref0 = -m[0], ref1 = -m[1];
  sum[0] = sum[1] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    const float v0 = ex2(fmaf(fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y), qs[0], ref0));
    const float v1 = ex2(fmaf(fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w), qs[0], ref0));
    const float v2 = ex2(fmaf(fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y), qs[1], ref1));
    const float v3 = ex2(fmaf(fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w), qs[1], ref1));
    sum[0] += v0 + v1;
    sum[1] += v2 + v3;
    const int kk = nt >> 1, off = (nt & 1) << 1;
    a[kk][off] = pack_f16(v0, v1);
    a[kk][off + 1] = pack_f16(v2, v3);
  }
}

__device__ __forceinline__ void apply_max_rescale(const float (&top)[2], const bool (&up)[2], float (&m)[2],
                                                  float (&l)[2], float (&o)[16][4]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
    m[r] = up[r] ? top[r] : m[r];
    l[r] *= alpha;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][2 * r] *= alpha, o[nt][2 * r + 1] *= alpha;
  }
}

__device__ __forceinline__ void scores_track_max(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float (&m)[2], float (&l)[2], float (&o)[16][4],
                                                 int lane) {
  const int c = 2 * (lane & 3);
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y));
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) apply_max_rescale(top, up, m, l, o);
}

__device__ __forceinline__ void reduce_top(float (&top)[2], const float (&qs)[2]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
  }
}

template <int warps, bool no_unroll_q>
__device__ __forceinline__ bool load_q_stage(const Params& p, unsigned char* smem, int h, int row0, int warp, int lane,
                                             int gid, uint32_t (&qa)[4][4], float (&qs)[2]) {
  constexpr int block_rows = warps * 16;
  unsigned char* q8 = smem + warp * 16 * head_dim;
  float* qscale = reinterpret_cast<float*>(smem + block_rows * head_dim) + warp * 16;
  bool any_query = false;
  if (p.ops.q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll(no_unroll_q ? 1 : 16)
#endif
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i;
      uint32_t word = 0u;
      float qs_i = -1.f;
      if (r < p.rows) {
        qs_i = p.ops.q_scale[std::size_t(h) * p.rows + r];
        if (qs_i >= 0.f) {
          any_query = true;
          word = *reinterpret_cast<const uint32_t*>(p.ops.q + (std::size_t(h) * p.rows + r) * head_dim + 4 * lane);
        }
      }
      *reinterpret_cast<uint32_t*>(q8 + swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) = word;
      if (lane == 0) qscale[i] = qs_i;
    }
  } else {
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i, e = r < p.rows ? (p.order ? p.order[std::size_t(h) * p.rows + r] : r) : -1;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (e >= 0 && e < p.src.queries) {
        any_query = true;
        load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
      }
      rotate(x, lane);
      float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<uint32_t*>(q8 + swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) =
          pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      if (lane == 0) qscale[i] = (e >= 0 && e < p.src.queries) ? a * (scale_log2 / 127.f) : -1.f;
    }
  }
  __syncwarp();
  const int row = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) ldsm4(qa[kc], to_smem(q8) + swizzle_xor8(row, 2 * kc + (lane >> 4), head_dim));
  qs[0] = qscale[gid];
  qs[1] = qscale[gid + 8];
  return __syncthreads_or(any_query);
}

template <class Pv, int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas<Pv, warps, stages>)) attend_dense(const Params p) {
  using S = Smem<Pv, stages>;
  constexpr int threads = warps * 32, block_rows = warps * 16;
  constexpr bool k_fp8 = std::is_same_v<Pv, PvFp8>;
  constexpr bool k_pair = (warps <= 8);
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t base = to_smem(smem);

  static_assert(threads % 128 == 0, "the copy offsets assume a multiple of 128 threads");

  tela::kernels::pdl_wait();

  if constexpr (!k_fp8) {
    const int warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, false>(p, smem, h, row0, warp, lane, gid, qa, qs)) return;
    const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    const char* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * k_bytes;
    const char* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * Pv::v_bytes;
    const float2* ksg = p.ops.k_scale + std::size_t(h) * p.tiles * tile;
    const float* vpg = Pv::has_tile_v ? p.ops.v_peak + std::size_t(h) * p.tiles * head_dim : nullptr;
    const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim), vdst = k_bytes + Pv::v_dst(tid);
    const std::ptrdiff_t start_tile = p.reverse_kv ? (p.tiles - 1) : 0;
    const std::ptrdiff_t step_dir = p.reverse_kv ? -1 : 1;
    const char* ksrc = kg + start_tile * k_bytes + 16 * tid;
    const char* vsrc = vg + start_tile * Pv::v_bytes + 16 * tid;
    ksg += start_tile * tile;
    if constexpr (Pv::has_tile_v) vpg += start_tile * head_dim;
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const uint32_t st = base + slot * S::stage;
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
      if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
      if constexpr (Pv::has_tile_v)
        if (tid >= 32 && tid < 64)
          cp_async16(base + S::scales + slot * S::per_stage + tile * 8 + 16 * (tid - 32), vpg + 4 * (tid - 32));
      ksrc += step_dir * k_bytes, vsrc += step_dir * Pv::v_bytes, ksg += step_dir * tile;
      if constexpr (Pv::has_tile_v) vpg += step_dir * head_dim;
    };
#pragma unroll
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    float c[2] = {-INFINITY, -INFINITY};
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(next);
      cp_commit();
      next = next + 1 == stages ? 0 : next + 1;
      const uint32_t kt = base + slot * S::stage;
      const unsigned char* scales = smem + S::scales + slot * S::per_stage;
      slot = slot + 1 == stages ? 0 : slot + 1;
      const float2* ks = reinterpret_cast<const float2*>(scales);
      const float* vp = reinterpret_cast<const float*>(scales + tile * 8);
      if constexpr (std::is_same_v<Pv, PvF16>) {
        uint32_t a[4][4];
        float sum[2];
        scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
        if (__any_sync(0xffffffffu, !(sum[0] <= Pv::limit && sum[1] <= Pv::limit))) {
          scores_track_max(kt, ks, qa, qs, m, l, o, lane);
          scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
        }
        if (__any_sync(0xffffffffu, ((live_q & 1u) && sum[0] > p.pv_eps) || ((live_q & 2u) && sum[1] > p.pv_eps))) {
          l[0] += sum[0];
          l[1] += sum[1];
          Pv::accumulate_packed(a, kt + k_bytes, lane, o);
        }
      } else {
        float t[8][4], top[2];
        scores_and_scale<k_pair>(kt, ks, qa, lane, t, top);
        reduce_top(top, qs);
        if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + p.pv_tau) ||
                                         ((live_q & 2u) && top[1] > m[1] + p.pv_tau)))
          continue;
        float ref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          ref[r] = fmaxf(m[r] - 20.f, top[r]);
          alpha[r] = ex2(c[r] - ref[r]);
          c[r] = ref[r];
          m[r] = fmaxf(m[r], ref[r]);
        }
        if constexpr (k_pair) {
          uint32_t pa[2][4];
          unsigned sum[2];
          PvInt8::pack_softmax(t, qs, ref, pa, sum);
          l[0] = fmaf(l[0], alpha[0], float(sum[0]));
          l[1] = fmaf(l[1], alpha[1], float(sum[1]));
          PvInt8::pv_accum(pa, kt + k_bytes, vp, lane, alpha, o);
        } else {
          PvInt8::pv_accum_lean(t, qs, ref, kt + k_bytes, vp, lane, alpha, l, o);
        }
      }
    }
    cp_wait<0>();
    tela::kernels::pdl_launch_dependents();
    store_dense_output<false, false>(o, l, row0, gid, t4, h, p.rows, p.src.queries, p.out_heads, p.order, p.out,
                                     [&](int d) { return Pv::v_scale2(p.ops, h, d); });
    return;
  }

  int* meta = reinterpret_cast<int*>(smem + S::bytes);
  if (tid == 0) meta[0] = int(blockIdx.x);
  __syncthreads();

  while (meta[0] < p.total_tiles) {
    if (tid == 0) {
      std::uint32_t h_u = 0u, qb_u = 0u;
      p.q_blocks_div.divmod(std::uint32_t(meta[0]), h_u, qb_u);
      meta[1] = int(h_u);
      meta[2] = int(qb_u) * block_rows;
    }
    __syncthreads();
    const int h_init = meta[1], warp_init = tid >> 5, row0_init = meta[2] + warp_init * 16;

    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, true>(p, smem, h_init, row0_init, warp_init, lane, lane >> 2, qa, qs)) {
      const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
      if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      continue;
    }
    const unsigned state = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    int tile_off = h_init * p.tiles + (p.reverse_kv ? (p.tiles - 1) : 0);
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const std::size_t toff = std::size_t(tile_off);
      const char* ksrc = reinterpret_cast<const char*>(p.ops.k) + toff * k_bytes + 16 * tid;
      const char* vsrc = static_cast<const char*>(p.ops.v) + toff * Pv::v_bytes + 16 * tid;
      const float2* ksg = p.ops.k_scale + toff * tile;
      const uint32_t st = base + slot * S::stage;
      const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim);
      const uint32_t vdst = k_bytes + Pv::v_dst(tid);
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
      if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
      tile_off += p.reverse_kv ? -1 : 1;
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;

    uint32_t o16[16][2];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o16[nt][0] = o16[nt][1] = 0u;
    int acc_n = 0;
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      const int cur_slot = (stages == 2) ? (j & 1) : slot;
      const int nxt_slot = (stages == 2) ? (cur_slot ^ 1) : next;
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(nxt_slot);
      cp_commit();
      if constexpr (stages != 2) {
        slot = slot + 1 == stages ? 0 : slot + 1;
        next = next + 1 == stages ? 0 : next + 1;
      }
      const uint32_t kt = base + cur_slot * S::stage;
      const uint32_t ks_s = base + S::scales + cur_slot * S::per_stage;
      float t[8][4], top[2];
      scores_and_scale_fp8(kt, ks_s, qa, lane, t, top);
      reduce_top(top, qs);
      const bool active = __any_sync(0xffffffffu, ((state & 1u) && top[0] > m[0] + p.pv_tau) ||
                                                      ((state & 2u) && top[1] > m[1] + p.pv_tau));
      if (!active) continue;
      const bool up[2] = {((state & 1u) != 0u) && top[0] > m[0] + PvFp8::slack,
                          ((state & 2u) != 0u) && top[1] > m[1] + PvFp8::slack};
      if (__any_sync(0xffffffffu, up[0] || up[1])) {
        if (acc_n > 0) {
          flush_f16(o16, o);
          acc_n = 0;
        }
        apply_max_rescale(top, up, m, l, o);
      }
      PvFp8::softmax_pv(t, qs, m, kt + k_bytes, lane, l, o16);
      if (++acc_n == PvFp8::f16_flush_tiles) {
        flush_f16(o16, o);
        acc_n = 0;
      }
    }
    if (acc_n > 0) flush_f16(o16, o);
    cp_wait<0>();
    const int h_ep = meta[1], row0_ep = meta[2] + (tid >> 5) * 16;
    const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
    if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
    store_dense_output<false, false>(o, l, row0_ep, lane >> 2, lane & 3, h_ep, p.rows, p.src.queries, p.out_heads,
                                     p.order, p.out, [&](int d) { return Pv::v_scale2(p.ops, h_ep, d); });
    if (next_tile < p.total_tiles) __syncthreads();
  }
}

template <class Pv, int warps, int stages>
void launch(Params p, cudaStream_t stream) {
  constexpr int bytes = Smem<Pv, stages>::total_bytes;
  configure_smem<attend_dense<Pv, warps, stages>>(bytes);
  p.q_blocks = div_up(p.rows, warps * 16);
  p.total_tiles = p.q_blocks * p.heads;
  p.q_blocks_div = tela::kernels::FastDiv::make(std::uint32_t(p.q_blocks));
  if (p.total_tiles <= 0) return;
  if constexpr (!std::is_same_v<Pv, PvFp8>) {
    const dim3 grid(std::uint32_t(p.q_blocks), std::uint32_t(p.heads));
    CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                         tela::kernels::device_supports_pdl(), p));
    return;
  }
  const int max_ctas = tela::kernels::device_sm_count() * min_ctas<Pv, warps, stages>;
  dim3 grid(std::uint32_t(p.total_tiles));
  if (p.ops.k_sum != nullptr && p.total_tiles > max_ctas) {
    p.tile_counter = reinterpret_cast<std::uint32_t*>(p.ops.k_sum);
    CUDA_CHECK(cudaMemsetAsync(p.tile_counter, 0, sizeof(std::uint32_t), stream));
    grid = dim3(std::uint32_t(max_ctas));
  } else {
    p.tile_counter = nullptr;
  }
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                       tela::kernels::device_supports_pdl(), p));
}

}

#if !defined(TELA_HAVE_SM120_ARCH)
Shape pick_fp4_shape_120a(const Device&, Fp4PvMode) { return Shape{8, 3}; }
void prepare_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Fp4PvMode, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void run_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Shape, Fp4PvMode,
                        __nv_bfloat16*, cudaStream_t, int, int) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void repack_dense_int8_to_fp4_120a(const DenseOperands&, int, int, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
#endif

Shape pick_shape(Path path, const Device& device) {
  switch (path) {
    case Path::mma_int8_f16:
      return device.smem_per_sm >= Smem<PvF16, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp8:
      if (device.smem_per_sm >= 2 * (Smem<PvFp8, 2>::total_bytes + 1024)) return Shape{4, 2};
      return device.smem_per_sm >= Smem<PvFp8, 3>::total_bytes + 1024 ? Shape{8, 3} : Shape{4, 2};
    case Path::mma_int8:
      return device.smem_per_sm >= Smem<PvInt8, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp4:
      return pick_fp4_shape_120a(device, k_default_fp4_pv_mode);
    case Path::mma_f16:
      throw std::runtime_error(
          "pick_shape: Path::mma_f16 is served by sol::attend_sol (sm_70 fp16 backend), not by the dense kernels");
  }
  return Shape{8, 3};
}

template <class Pv>
void dispatch(const Params& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 42:
      if constexpr (!std::is_same_v<Pv, PvF16>) return launch<Pv, 4, 2>(p, stream);
      break;
    case 43: return launch<Pv, 4, 3>(p, stream);
    case 82: return launch<Pv, 8, 2>(p, stream);
    case 83: return launch<Pv, 8, 3>(p, stream);
    case 122:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 2>(p, stream);
      return launch<Pv, 4, 2>(p, stream);
    case 123:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 3>(p, stream);
      return launch<Pv, 4, 2>(p, stream);
  }
  throw std::runtime_error("dense attention: no kernel for " + std::to_string(shape.warps) + " warps x " +
                           std::to_string(shape.stages) + " stages");
}

void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads, int kv_rows) {
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  auto make_params = [&](float pv_tau) {
    const float pv_eps = pv_tau > -120.f ? std::exp2(pv_tau) : 0.f;
    return Params{src, order, ops, rows, div_up(eff_kv, tile), heads, eff_out_heads, out, pv_tau, pv_eps, true,
                  nullptr, 0, 0, {}};
  };
  switch (path) {
    case Path::mma_int8_f16: return dispatch<PvF16>(make_params(PvF16::pv_tau), shape, stream);
    case Path::mma_fp8: return dispatch<PvFp8>(make_params(PvFp8::pv_tau), shape, stream);
    case Path::mma_int8: return dispatch<PvInt8>(make_params(PvInt8::pv_tau), shape, stream);
    case Path::mma_fp4:
      return run_dense_fp4_120a(src, order, rows, heads, ops, shape, k_default_fp4_pv_mode, out, stream, eff_out_heads,
                                eff_kv);
    case Path::mma_f16:
      throw std::runtime_error(
          "run_dense: Path::mma_f16 is served by sol::attend_sol (sm_70 fp16 backend), not by the dense kernels");
  }
}

}
