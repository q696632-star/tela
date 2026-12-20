#include "models/h3/kernels/video_vae_common.cuh"
#include "kernels/attn/common/ptx.cuh"

#include "core/check.h"

#include <cstddef>

namespace tela::vae {
namespace {

namespace ptx = tela::attn::ptx;
namespace w4 = tela::linear::int4::detail;

// 2-stage BM=64 BN=256 BK=128 union (41.25 KB) overlays epilogue on main to fit 2 CTAs/SM at 100 KB carveout with 0 spills.

struct DecW4Swi128Smem {
  union {
    struct {
      alignas(128) std::uint8_t A[2][64 * 64];
      alignas(128) std::uint8_t B[2][256 * 64];
      alignas(128) __half sA[2][64];
      alignas(128) __half sB[2][256];
    } main;
    alignas(128) float epi[64][132];
  };
};

struct DecW4ResSmem {
  union {
    struct {
      alignas(128) std::uint8_t A[2][128 * 64];
      alignas(128) std::uint8_t B[2][128 * 64];
      alignas(128) __half sA[2][2][128];
      alignas(128) __half sB[2][2][128];
    } main;
    alignas(128) __half epi_h[128][136];
  };
};

__global__ void __launch_bounds__(128, 2)
gemm_dec_w4a4_swiglu_quant_kernel(const std::uint8_t* __restrict__ q_x, const __half* __restrict__ s_x, int s_x_stride,
                                  const std::uint8_t* __restrict__ q_w, const __half* __restrict__ s_w,
                                  const __nv_bfloat16* __restrict__ bias, int M, int N_half, int K,
                                  std::uint8_t* __restrict__ q_out, __half* __restrict__ s_out, int s_out_stride,
                                  bool n_serpentine) {
  extern __shared__ std::uint8_t smem_raw[];
  DecW4Swi128Smem& sm = *reinterpret_cast<DecW4Swi128Smem*>(smem_raw);

  constexpr int kBM = 64;
  const int n_tiles = N_half >> 7;
  const int m_tiles = (M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  w4::map_cta_swizzle(int(blockIdx.x), m_tiles, n_tiles, n_serpentine, tile_m, tile_n);

  const int bm = tile_m * kBM, bn = tile_n * 128;
  const int N_total = N_half * 2, k_bytes = K >> 1, num_k = K >> 7;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, gid = lane >> 2, t4 = lane & 3;

  auto glob_n = [&](int r) -> int { return (r < 128) ? (bn + r) : (N_half + bn + (r - 128)); };
  auto issue_stage = [&](int kt, int st) {
    const int k_off = kt * 64;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 2, c = idx & 3;
      const int gr = bm + r;
      const bool pred = gr < M;
      w4::cp_async_cg_16(sm.main.A[st] + w4::swizzle64_offset(r, c),
                  q_x + std::size_t(min(gr, M - 1)) * k_bytes + k_off + c * 16, pred);
    }
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 2, c = idx & 3;
      w4::cp_async_cg_16(sm.main.B[st] + w4::swizzle64_offset(r, c),
                  q_w + std::size_t(glob_n(r)) * k_bytes + k_off + c * 16, true);
    }
    if (tid < 8) {
      const int r = tid * 8, gr = bm + r;
      const bool pred = gr < M;
      w4::cp_async_cg_16(&sm.main.sA[st][r], &s_x[std::size_t(kt) * s_x_stride + (pred ? gr : 0)], pred);
    } else if (tid < 40) {
      const int r = (tid - 8) * 8;
      w4::cp_async_cg_16(&sm.main.sB[st][r], &s_w[std::size_t(kt) * N_total + glob_n(r)], true);
    }
    ptx::cp_commit();
  };

  issue_stage(0, 0);

  float acc[2][16][4] = {};

  for (int kt = 0; kt < num_k; ++kt) {
    ptx::cp_wait<0>();
    __syncthreads();
    if (kt + 1 < num_k) issue_stage(kt + 1, (kt + 1) & 1);
    const int st = kt & 1;

    float sa[2][2];
    std::uint32_t fa0[2][4], fa1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm * 32 + mi * 16 + gid;
      sa[mi][0] = __half2float(sm.main.sA[st][r0]);
      sa[mi][1] = __half2float(sm.main.sA[st][r0 + 8]);
      const int ra = wm * 32 + mi * 16 + (lane & 15);
      const int ca = lane >> 4;
      ptx::ldsm4(fa0[mi], ptx::to_smem(sm.main.A[st] + w4::swizzle64_offset(ra, ca)));
      ptx::ldsm4(fa1[mi], ptx::to_smem(sm.main.A[st] + w4::swizzle64_offset(ra, 2 + ca)));
    }
#pragma unroll
    for (int ni2 = 0; ni2 < 8; ++ni2) {
      const int b_base = (ni2 < 4) ? (wn * 64 + ni2 * 16) : (128 + wn * 64 + (ni2 - 4) * 16);
      const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
      std::uint32_t fb0[4], fb1[4];
      ptx::ldsm4(fb0, ptx::to_smem(sm.main.B[st] + w4::swizzle64_offset(br, (lane >> 3) & 1)));
      ptx::ldsm4(fb1, ptx::to_smem(sm.main.B[st] + w4::swizzle64_offset(br, 2 + ((lane >> 3) & 1))));
      const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
      const float2 sb0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.main.sB[st][b_base + t4 * 2]));
      const float2 sb1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.main.sB[st][b_base + 8 + t4 * 2]));
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int d0[4], d1[4];
        w4::mma_s4_m16n8k64_zero(d0[0], d0[1], d0[2], d0[3], fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], fb0[0], fb0[1]);
        w4::mma_s4_m16n8k64_zero(d1[0], d1[1], d1[2], d1[3], fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], fb0[2], fb0[3]);
        w4::mma_s4_m16n8k64_acc(d0[0], d0[1], d0[2], d0[3], fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], fb1[0], fb1[1]);
        w4::mma_s4_m16n8k64_acc(d1[0], d1[1], d1[2], d1[3], fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], fb1[2], fb1[3]);
        acc[mi][n0][0] = fmaf(float(d0[0]), sa[mi][0] * sb0.x, acc[mi][n0][0]);
        acc[mi][n0][1] = fmaf(float(d0[1]), sa[mi][0] * sb0.y, acc[mi][n0][1]);
        acc[mi][n0][2] = fmaf(float(d0[2]), sa[mi][1] * sb0.x, acc[mi][n0][2]);
        acc[mi][n0][3] = fmaf(float(d0[3]), sa[mi][1] * sb0.y, acc[mi][n0][3]);
        acc[mi][n1][0] = fmaf(float(d1[0]), sa[mi][0] * sb1.x, acc[mi][n1][0]);
        acc[mi][n1][1] = fmaf(float(d1[1]), sa[mi][0] * sb1.y, acc[mi][n1][1]);
        acc[mi][n1][2] = fmaf(float(d1[2]), sa[mi][1] * sb1.x, acc[mi][n1][2]);
        acc[mi][n1][3] = fmaf(float(d1[3]), sa[mi][1] * sb1.y, acc[mi][n1][3]);
      }
    }
  }
  __syncthreads();

  auto silu_mul = [](float g, float u) -> float { return (g * __frcp_rn(1.f + __expf(-g))) * u; };
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int c_loc = wn * 64 + ni * 8 + t4 * 2;
    const float2 bg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + bn + c_loc));
    const float2 bu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + N_half + bn + c_loc));
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm * 32 + mi * 16 + gid, r1 = r0 + 8;
      sm.epi[r0][c_loc]     = silu_mul(acc[mi][ni][0] + bg.x, acc[mi][ni + 8][0] + bu.x);
      sm.epi[r0][c_loc + 1] = silu_mul(acc[mi][ni][1] + bg.y, acc[mi][ni + 8][1] + bu.y);
      sm.epi[r1][c_loc]     = silu_mul(acc[mi][ni][2] + bg.x, acc[mi][ni + 8][2] + bu.x);
      sm.epi[r1][c_loc + 1] = silu_mul(acc[mi][ni][3] + bg.y, acc[mi][ni + 8][3] + bu.y);
    }
  }
  __syncthreads();

  const int hw = tid >> 4, l16 = tid & 15;
#pragma unroll
  for (int pass = 0; pass < 8; ++pass) {
    const int r = pass * 8 + hw;
    const int gr = bm + r;
    if (gr < M) {
      const float4 a4 = *reinterpret_cast<const float4*>(&sm.epi[r][l16 * 8]);
      const float4 b4 = *reinterpret_cast<const float4*>(&sm.epi[r][l16 * 8 + 4]);
      float v[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
      w4::walsh_hadamard<128>(v, l16);
      __half sh;
      const std::uint32_t packed = w4::quantize_group_pack<128>(v, 1.0f, sh);
      *reinterpret_cast<std::uint32_t*>(q_out + std::size_t(gr) * (N_half / 2) + (bn / 2) + l16 * 4) = packed;
      if (l16 == 0) s_out[std::size_t(tile_n) * s_out_stride + gr] = sh;
    }
  }
}

// Dynamic SMEM union (34 KB) fits 2 CTAs/SM at 100 KB carveout; GroupSize=128 hoists fa0/fa1 and GroupSize=64 avoids unrolling sub for 0 spills.
template <int GroupSize>
__global__ void __launch_bounds__(128, 2)
gemm_dec_w4a4_res_kernel(const std::uint8_t* __restrict__ q_x, const __half* __restrict__ s_x, int s_x_stride,
                         const std::uint8_t* __restrict__ q_w, const __half* __restrict__ s_w,
                         const __nv_bfloat16* __restrict__ bias, const float* __restrict__ scale,
                         int M, int N, int K, __half* __restrict__ x_inout, bool n_serpentine) {
  extern __shared__ std::uint8_t smem_raw[];
  DecW4ResSmem& sm = *reinterpret_cast<DecW4ResSmem*>(smem_raw);
  constexpr int kBM = 128, kBN = 128;
  const int n_tiles = N >> 7;
  const int m_tiles = (M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  w4::map_cta_swizzle(int(blockIdx.x), m_tiles, n_tiles, n_serpentine, tile_m, tile_n);

  const int bm = tile_m * kBM, bn = tile_n * kBN;
  const int k_bytes = K >> 1, num_k = K >> 7;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, gid = lane >> 2, t4 = lane & 3;

  auto issue_stage = [&](int kt, int st) {
    const int k_off = kt * 64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 2, c = idx & 3;
      const int gr = bm + r;
      const bool pred = gr < M;
      w4::cp_async_cg_16(sm.main.A[st] + w4::swizzle64_offset(r, c),
                  q_x + std::size_t(min(gr, M - 1)) * k_bytes + k_off + c * 16, pred);
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 2, c = idx & 3;
      w4::cp_async_cg_16(sm.main.B[st] + w4::swizzle64_offset(r, c),
                  q_w + std::size_t(bn + r) * k_bytes + k_off + c * 16, true);
    }
    if constexpr (GroupSize == 128) {
      if (tid < 16) {
        const int r = tid * 8, gr = bm + r;
        const bool pred = gr < M;
        w4::cp_async_cg_16(&sm.main.sA[st][0][r], &s_x[std::size_t(kt) * s_x_stride + (pred ? gr : 0)], pred);
      } else if (tid < 32) {
        const int r = (tid - 16) * 8;
        w4::cp_async_cg_16(&sm.main.sB[st][0][r], &s_w[std::size_t(kt) * N + bn + r], true);
      }
    } else {
      const int g0 = kt * 2;
      if (tid < 32) {
        const int gs = tid >> 4, r = (tid & 15) * 8, gr = bm + r;
        const bool pred = gr < M;
        w4::cp_async_cg_16(&sm.main.sA[st][gs][r], &s_x[std::size_t(g0 + gs) * s_x_stride + (pred ? gr : 0)], pred);
      } else if (tid < 64) {
        const int idx = tid - 32, gs = idx >> 4, r = (idx & 15) * 8;
        w4::cp_async_cg_16(&sm.main.sB[st][gs][r], &s_w[std::size_t(g0 + gs) * N + bn + r], true);
      }
    }
    ptx::cp_commit();
  };

  issue_stage(0, 0);
  float acc[4][8][4] = {};

  for (int kt = 0; kt < num_k; ++kt) {
    ptx::cp_wait<0>();
    __syncthreads();
    if (kt + 1 < num_k) issue_stage(kt + 1, (kt + 1) & 1);
    const int st = kt & 1;

    if constexpr (GroupSize == 128) {
      float sa[4][2];
      std::uint32_t fa0[4][4], fa1[4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        sa[mi][0] = __half2float(sm.main.sA[st][0][wm * 64 + mi * 16 + gid]);
        sa[mi][1] = __half2float(sm.main.sA[st][0][wm * 64 + mi * 16 + gid + 8]);
        const int ra = wm * 64 + mi * 16 + (lane & 15);
        const int ca = lane >> 4;
        ptx::ldsm4(fa0[mi], ptx::to_smem(sm.main.A[st] + w4::swizzle64_offset(ra, ca)));
        ptx::ldsm4(fa1[mi], ptx::to_smem(sm.main.A[st] + w4::swizzle64_offset(ra, 2 + ca)));
      }
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int b_base = wn * 64 + ni2 * 16;
        const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t fb0[4], fb1[4];
        ptx::ldsm4(fb0, ptx::to_smem(sm.main.B[st] + w4::swizzle64_offset(br, (lane >> 3) & 1)));
        ptx::ldsm4(fb1, ptx::to_smem(sm.main.B[st] + w4::swizzle64_offset(br, 2 + ((lane >> 3) & 1))));
        const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
        const float2 sb0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.main.sB[st][0][b_base + t4 * 2]));
        const float2 sb1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.main.sB[st][0][b_base + 8 + t4 * 2]));
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          int d0[4], d1[4];
          w4::mma_s4_m16n8k64_zero(d0[0], d0[1], d0[2], d0[3], fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], fb0[0], fb0[1]);
          w4::mma_s4_m16n8k64_zero(d1[0], d1[1], d1[2], d1[3], fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], fb0[2], fb0[3]);
          w4::mma_s4_m16n8k64_acc(d0[0], d0[1], d0[2], d0[3], fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], fb1[0], fb1[1]);
          w4::mma_s4_m16n8k64_acc(d1[0], d1[1], d1[2], d1[3], fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], fb1[2], fb1[3]);
          acc[mi][n0][0] = fmaf(float(d0[0]), sa[mi][0] * sb0.x, acc[mi][n0][0]);
          acc[mi][n0][1] = fmaf(float(d0[1]), sa[mi][0] * sb0.y, acc[mi][n0][1]);
          acc[mi][n0][2] = fmaf(float(d0[2]), sa[mi][1] * sb0.x, acc[mi][n0][2]);
          acc[mi][n0][3] = fmaf(float(d0[3]), sa[mi][1] * sb0.y, acc[mi][n0][3]);
          acc[mi][n1][0] = fmaf(float(d1[0]), sa[mi][0] * sb1.x, acc[mi][n1][0]);
          acc[mi][n1][1] = fmaf(float(d1[1]), sa[mi][0] * sb1.y, acc[mi][n1][1]);
          acc[mi][n1][2] = fmaf(float(d1[2]), sa[mi][1] * sb1.x, acc[mi][n1][2]);
          acc[mi][n1][3] = fmaf(float(d1[3]), sa[mi][1] * sb1.y, acc[mi][n1][3]);
        }
      }
    } else {
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        std::uint32_t fa[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          ptx::ldsm4(fa[mi], ptx::to_smem(sm.main.A[st] + w4::swizzle64_offset(wm * 64 + mi * 16 + (lane & 15), sub * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          const int b_base = wn * 64 + ni2 * 16;
          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          std::uint32_t fb[4];
          ptx::ldsm4(fb, ptx::to_smem(sm.main.B[st] + w4::swizzle64_offset(br, sub * 2 + ((lane >> 3) & 1))));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
          const float2 sb0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.main.sB[st][sub][b_base + t4 * 2]));
          const float2 sb1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.main.sB[st][sub][b_base + 8 + t4 * 2]));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const float sa0 = __half2float(sm.main.sA[st][sub][wm * 64 + mi * 16 + gid]);
            const float sa1 = __half2float(sm.main.sA[st][sub][wm * 64 + mi * 16 + gid + 8]);
            int d0[4], d1[4];
            w4::mma_s4_m16n8k64_zero(d0[0], d0[1], d0[2], d0[3], fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb[0], fb[1]);
            w4::mma_s4_m16n8k64_zero(d1[0], d1[1], d1[2], d1[3], fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb[2], fb[3]);
            acc[mi][n0][0] = fmaf(float(d0[0]), sa0 * sb0.x, acc[mi][n0][0]);
            acc[mi][n0][1] = fmaf(float(d0[1]), sa0 * sb0.y, acc[mi][n0][1]);
            acc[mi][n0][2] = fmaf(float(d0[2]), sa1 * sb0.x, acc[mi][n0][2]);
            acc[mi][n0][3] = fmaf(float(d0[3]), sa1 * sb0.y, acc[mi][n0][3]);
            acc[mi][n1][0] = fmaf(float(d1[0]), sa0 * sb1.x, acc[mi][n1][0]);
            acc[mi][n1][1] = fmaf(float(d1[1]), sa0 * sb1.y, acc[mi][n1][1]);
            acc[mi][n1][2] = fmaf(float(d1[2]), sa1 * sb1.x, acc[mi][n1][2]);
            acc[mi][n1][3] = fmaf(float(d1[3]), sa1 * sb1.y, acc[mi][n1][3]);
          }
        }
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int c_loc = wn * 64 + ni * 8 + t4 * 2;
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + bn + c_loc));
    const float2 s2 = *reinterpret_cast<const float2*>(scale + bn + c_loc);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
      *reinterpret_cast<__half2*>(&sm.epi_h[r0][c_loc]) =
          __float22half2_rn({(acc[mi][ni][0] + b2.x) * s2.x, (acc[mi][ni][1] + b2.y) * s2.y});
      *reinterpret_cast<__half2*>(&sm.epi_h[r1][c_loc]) =
          __float22half2_rn({(acc[mi][ni][2] + b2.x) * s2.x, (acc[mi][ni][3] + b2.y) * s2.y});
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 4, c = (idx & 15) * 8;
    const int gr = bm + r;
    if (gr < M) {
      uint4* xp = reinterpret_cast<uint4*>(x_inout + std::size_t(gr) * N + bn + c);
      const uint4 xraw = *xp;
      const uint4 yraw = *reinterpret_cast<const uint4*>(&sm.epi_h[r][c]);
      const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
      const __half2* yh = reinterpret_cast<const __half2*>(&yraw);
      uint4 ovec;
      __half2* oh = reinterpret_cast<__half2*>(&ovec);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 xf = __half22float2(xh[i]), yf = __half22float2(yh[i]);
        oh[i] = __float22half2_rn({xf.x + yf.x, xf.y + yf.y});
      }
      *xp = ovec;
    }
  }
}

}

void launch_dec_w4a4_swiglu_quant(const std::uint8_t* q_x, const __half* s_x, int s_x_stride,
                                  const std::uint8_t* q_w, const __half* s_w, const __nv_bfloat16* bias,
                                  int M, int N_half, int K, std::uint8_t* q_out, __half* s_out, int s_out_stride,
                                  cudaStream_t stream) {
  const int grid = ((M + 63) / 64) * (N_half / 128);
  if (grid <= 0) return;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const bool n_serpentine = w4::use_n_serpentine_swizzle(dev);
  ptx::configure_smem<gemm_dec_w4a4_swiglu_quant_kernel, true>(int(sizeof(DecW4Swi128Smem)));
  gemm_dec_w4a4_swiglu_quant_kernel<<<grid, 128, int(sizeof(DecW4Swi128Smem)), stream>>>(
      q_x, s_x, s_x_stride, q_w, s_w, bias, M, N_half, K, q_out, s_out, s_out_stride, n_serpentine);
  CUDA_CHECK(cudaGetLastError());
}

void launch_dec_w4a4_res(const std::uint8_t* q_x, const __half* s_x, int s_x_stride,
                         const std::uint8_t* q_w, const __half* s_w, const __nv_bfloat16* bias,
                         const float* scale, int M, int N, int K, int group, __half* x_inout, cudaStream_t stream) {
  const int grid = ((M + 127) / 128) * (N / 128);
  if (grid <= 0) return;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const bool n_serpentine = w4::use_n_serpentine_swizzle(dev);
  if (group == 128) {
    ptx::configure_smem<gemm_dec_w4a4_res_kernel<128>, true>(int(sizeof(DecW4ResSmem)));
    gemm_dec_w4a4_res_kernel<128><<<grid, 128, int(sizeof(DecW4ResSmem)), stream>>>(
        q_x, s_x, s_x_stride, q_w, s_w, bias, scale, M, N, K, x_inout, n_serpentine);
  } else {
    ptx::configure_smem<gemm_dec_w4a4_res_kernel<64>, true>(int(sizeof(DecW4ResSmem)));
    gemm_dec_w4a4_res_kernel<64><<<grid, 128, int(sizeof(DecW4ResSmem)), stream>>>(
        q_x, s_x, s_x_stride, q_w, s_w, bias, scale, M, N, K, x_inout, n_serpentine);
  }
  CUDA_CHECK(cudaGetLastError());
}

}
