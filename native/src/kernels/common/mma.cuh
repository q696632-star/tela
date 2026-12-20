#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::kernels {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// ---------------------------------------------------------------------------
// sm_70 (Volta) emulation layer.
//
// Volta has no ldmatrix, no mma.m16n8k16 / mma.m16n8k32 and no INT8 tensor core
// at all. The helpers below reproduce the Turing semantics at the fragment
// level, so every upstream kernel written against ldmatrix + the Turing mma
// keeps working unchanged on sm_70:
//
//   * ldmatrix.x2 / .x4  -> plain ld.shared + warp shuffles (identical bytes)
//   * mma.m16n8k16       -> FFMA software mma (fp32 accumulate, same map)
//   * mma.m16n8k32.s8    -> dp4a.s32.s32 (Volta's only integer dot product)
//
// Fragment layouts are the ones documented in the PTX ISA (9.7.16.5.8 for
// m16n8k16, 9.7.16.5.10 for m16n8k32); the comments below restate them so the
// emulation can be audited without the manual.
// ---------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750

__device__ __forceinline__ int sm70_lane_id() {
  int id = 0;
  asm("mov.u32 %0, %%laneid;" : "=r"(id));
  return id;
}

__device__ __forceinline__ std::uint32_t ld_shared_u32(std::uint32_t addr) {
  std::uint32_t v = 0u;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ std::uint32_t ld_shared_u16(std::uint32_t addr) {
  unsigned short v = 0u;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr));
  return static_cast<std::uint32_t>(v);
}

// ldmatrix.sync.aligned.m8n8.x4.shared.b16:
//   lane l supplies the address of row (l % 8) of matrix (l / 8); after the
//   load lane t holds the two b16 elements (row t / 4, cols 2 * (t % 4) and
//   2 * (t % 4) + 1) of every one of the four matrices.
// The emulation shuffles the row addresses around and issues one ld.shared.u32
// per matrix, so the resulting fragment bytes are identical to the hardware.
__device__ __forceinline__ void ldmatrix_x4_sm70(std::uint32_t (&r)[4], std::uint32_t addr) {
  const int lane = sm70_lane_id();
  const int row = lane >> 2;
  const int t4 = lane & 3;
  std::uint32_t base[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) base[m] = __shfl_sync(0xffffffffu, addr, 8 * m + row);
#pragma unroll
  for (int m = 0; m < 4; ++m) r[m] = ld_shared_u32(base[m] + 4 * t4);
}

// Same protocol with two matrices: lanes 0..15 supply the row addresses.
__device__ __forceinline__ void ldmatrix_x2_sm70(std::uint32_t (&r)[2], std::uint32_t addr) {
  const int lane = sm70_lane_id();
  const int row = lane >> 2;
  const int t4 = lane & 3;
  std::uint32_t base[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) base[m] = __shfl_sync(0xffffffffu, addr, 8 * m + row);
#pragma unroll
  for (int m = 0; m < 2; ++m) r[m] = ld_shared_u32(base[m] + 4 * t4);
}

// ldmatrix ... .trans: the 8x8 matrix is transposed on the fly, so lane t ends
// up with (row 2 * (t % 4), col t / 4) and (row 2 * (t % 4) + 1, col t / 4).
__device__ __forceinline__ void ldmatrix_x4_trans_sm70(std::uint32_t (&r)[4], std::uint32_t addr) {
  const int lane = sm70_lane_id();
  const int t4 = lane & 3;
  const int col = lane >> 2;
  std::uint32_t base[8];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    base[2 * m] = __shfl_sync(0xffffffffu, addr, 8 * m + 2 * t4);
    base[2 * m + 1] = __shfl_sync(0xffffffffu, addr, 8 * m + 2 * t4 + 1);
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const std::uint32_t lo = ld_shared_u16(base[2 * m] + 2 * col);
    const std::uint32_t hi = ld_shared_u16(base[2 * m + 1] + 2 * col);
    r[m] = lo | (hi << 16);
  }
}

template <bool IsBf16>
__device__ __forceinline__ float2 frag2_to_float2(std::uint32_t r) {
  if constexpr (IsBf16) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&r);
    return __bfloat1622float2(v);
  } else {
    const __half2 v = *reinterpret_cast<const __half2*>(&r);
    return __half22float2(v);
  }
}

// dp4a.s32.s32 d, a, b, c  ->  d = c + a0*b0 + a1*b1 + a2*b2 + a3*b3
// (byte i of a times byte i of b, i = 0 is the least significant byte).
__device__ __forceinline__ std::int32_t dp4a(std::int32_t c, std::uint32_t a, std::uint32_t b) {
  std::int32_t r = 0;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

// mma.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32, emulated with FFMA.
//
// Fragment layout (PTX ISA 9.7.16.5.8), groupID = lane >> 2, tig = lane & 3:
//   a0 = {A[g][2tig],     A[g][2tig + 1]}      a1 = {A[g+8][2tig],     A[g+8][2tig+1]}
//   a2 = {A[g][2tig + 8], A[g][2tig + 9]}      a3 = {A[g+8][2tig + 8], A[g+8][2tig + 9]}
//   b0 = {B[g][2tig],     B[g][2tig + 1]}      b1 = {B[g][2tig + 8], B[g][2tig + 9]}
//   d0 = D[g][2tig], d1 = D[g][2tig+1], d2 = D[g+8][2tig], d3 = D[g+8][2tig+1]
// with D[m][n] = sum_k A[m][k] * B[n][k] (B is the N x K operand).
//
// A row g / g+8 is owned by the four lanes with groupID g (registers a0..a3),
// and B row n is owned by the four lanes with groupID n, so the emulation
// gathers the 16 k values of each operand from those lanes and multiplies.
template <bool IsBf16>
__device__ __forceinline__ void mma_m16n8k16_sm70(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                                 std::uint32_t b1) {
  const int lane = sm70_lane_id();
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int n0 = 2 * tig;
  const int n1 = n0 + 1;
  float acc0 = d[0], acc1 = d[1], acc2 = d[2], acc3 = d[3];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int asrc = 4 * g + j;    // lane owning A row g (and g+8) at k = 2j, 2j+1
    const int bsrc0 = 4 * n0 + j;  // lane owning B row n0 at k = 2j, 2j+1
    const int bsrc1 = 4 * n1 + j;  // lane owning B row n1 at k = 2j, 2j+1
    const std::uint32_t a_lo = __shfl_sync(0xffffffffu, a[0], asrc);      // row g,   k = 2j, 2j+1
    const std::uint32_t a_hi = __shfl_sync(0xffffffffu, a[2], asrc);      // row g,   k = 2j+8, 2j+9
    const std::uint32_t a8_lo = __shfl_sync(0xffffffffu, a[1], asrc);    // row g+8, k = 2j, 2j+1
    const std::uint32_t a8_hi = __shfl_sync(0xffffffffu, a[3], asrc);    // row g+8, k = 2j+8, 2j+9
    const std::uint32_t n0_lo = __shfl_sync(0xffffffffu, b0, bsrc0);      // col n0,  k = 2j, 2j+1
    const std::uint32_t n0_hi = __shfl_sync(0xffffffffu, b1, bsrc0);      // col n0,  k = 2j+8, 2j+9
    const std::uint32_t n1_lo = __shfl_sync(0xffffffffu, b0, bsrc1);      // col n1,  k = 2j, 2j+1
    const std::uint32_t n1_hi = __shfl_sync(0xffffffffu, b1, bsrc1);      // col n1,  k = 2j+8, 2j+9
    const float2 a_lo_f = frag2_to_float2<IsBf16>(a_lo);
    const float2 a_hi_f = frag2_to_float2<IsBf16>(a_hi);
    const float2 a8_lo_f = frag2_to_float2<IsBf16>(a8_lo);
    const float2 a8_hi_f = frag2_to_float2<IsBf16>(a8_hi);
    const float2 n0_lo_f = frag2_to_float2<IsBf16>(n0_lo);
    const float2 n0_hi_f = frag2_to_float2<IsBf16>(n0_hi);
    const float2 n1_lo_f = frag2_to_float2<IsBf16>(n1_lo);
    const float2 n1_hi_f = frag2_to_float2<IsBf16>(n1_hi);
    acc0 = fmaf(a_lo_f.x, n0_lo_f.x, acc0);
    acc0 = fmaf(a_lo_f.y, n0_lo_f.y, acc0);
    acc0 = fmaf(a_hi_f.x, n0_hi_f.x, acc0);
    acc0 = fmaf(a_hi_f.y, n0_hi_f.y, acc0);
    acc1 = fmaf(a_lo_f.x, n1_lo_f.x, acc1);
    acc1 = fmaf(a_lo_f.y, n1_lo_f.y, acc1);
    acc1 = fmaf(a_hi_f.x, n1_hi_f.x, acc1);
    acc1 = fmaf(a_hi_f.y, n1_hi_f.y, acc1);
    acc2 = fmaf(a8_lo_f.x, n0_lo_f.x, acc2);
    acc2 = fmaf(a8_lo_f.y, n0_lo_f.y, acc2);
    acc2 = fmaf(a8_hi_f.x, n0_hi_f.x, acc2);
    acc2 = fmaf(a8_hi_f.y, n0_hi_f.y, acc2);
    acc3 = fmaf(a8_lo_f.x, n1_lo_f.x, acc3);
    acc3 = fmaf(a8_lo_f.y, n1_lo_f.y, acc3);
    acc3 = fmaf(a8_hi_f.x, n1_hi_f.x, acc3);
    acc3 = fmaf(a8_hi_f.y, n1_hi_f.y, acc3);
  }
  d[0] = acc0;
  d[1] = acc1;
  d[2] = acc2;
  d[3] = acc3;
}

// mma.m16n8k32.row.col.s32.s8.s8.s32, emulated with dp4a.
//
// Fragment layout (PTX ISA 9.7.16.5.10), groupID = lane >> 2, tig = lane & 3:
//   a0 = A[g][4tig .. 4tig+3]      a1 = A[g+8][4tig .. 4tig+3]
//   a2 = A[g][4tig+16 .. +19]      a3 = A[g+8][4tig+16 .. +19]
//   b0 = B[g][4tig .. 4tig+3]      b1 = B[g][4tig+16 .. 4tig+19]
//   d0 = D[g][2tig], d1 = D[g][2tig+1], d2 = D[g+8][2tig], d3 = D[g+8][2tig+1]
// with D[m][n] = sum_k A[m][k] * B[n][k] over 32 int8 products.
//
// The register order matters: the four A registers are (row g, low k), (row g+8,
// low k), (row g, high k), (row g+8, high k) - the row changes before the k half.
//
// A 32-wide k axis is cut into 8 chunks of 4 bytes; chunk c lives in the lane
// with groupID g (A) resp. groupID n (B) and tig = c % 4, so the emulation
// shuffles the chunk words around and issues 8 dp4a per accumulator.
__device__ __forceinline__ void mma_m16n8k32_s8_sm70(std::int32_t (&d)[4], const std::uint32_t (&a)[4],
                                                     std::uint32_t b0, std::uint32_t b1) {
  const int lane = sm70_lane_id();
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int n0 = 2 * tig;
  const int n1 = n0 + 1;
  std::int32_t acc0 = d[0], acc1 = d[1], acc2 = d[2], acc3 = d[3];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int peer = c & 3;
    const int asrc = 4 * g + peer;
    const int bsrc0 = 4 * n0 + peer;
    const int bsrc1 = 4 * n1 + peer;
    if (c < 4) {
      // chunk c covers k = 4c .. 4c+3: a0 = row g, a1 = row g+8.
      const std::uint32_t a_row = __shfl_sync(0xffffffffu, a[0], asrc);
      const std::uint32_t a_row8 = __shfl_sync(0xffffffffu, a[1], asrc);
      const std::uint32_t n0_lo = __shfl_sync(0xffffffffu, b0, bsrc0);
      const std::uint32_t n1_lo = __shfl_sync(0xffffffffu, b0, bsrc1);
      acc0 = dp4a(acc0, a_row, n0_lo);
      acc1 = dp4a(acc1, a_row, n1_lo);
      acc2 = dp4a(acc2, a_row8, n0_lo);
      acc3 = dp4a(acc3, a_row8, n1_lo);
    } else {
      // chunk c covers k = 4c+16 .. 4c+19: a2 = row g, a3 = row g+8.
      const std::uint32_t a_row = __shfl_sync(0xffffffffu, a[2], asrc);
      const std::uint32_t a_row8 = __shfl_sync(0xffffffffu, a[3], asrc);
      const std::uint32_t n0_hi = __shfl_sync(0xffffffffu, b1, bsrc0);
      const std::uint32_t n1_hi = __shfl_sync(0xffffffffu, b1, bsrc1);
      acc0 = dp4a(acc0, a_row, n0_hi);
      acc1 = dp4a(acc1, a_row, n1_hi);
      acc2 = dp4a(acc2, a_row8, n0_hi);
      acc3 = dp4a(acc3, a_row8, n1_hi);
    }
  }
  d[0] = acc0;
  d[1] = acc1;
  d[2] = acc2;
  d[3] = acc3;
}

// mma.m16n8k32.row.col.s32.u8.s8.s32, emulated with dp4a.
//
// Same fragment layout as the s8 x s8 case above, but the A operand is
// *unsigned* 8-bit while B is *signed* 8-bit. dp4a reads both operands as
// signed bytes, so the unsigned A bytes need a correction:
//   u8(a) * b = s8(a) * b + 256 * b      for every byte whose high bit is set.
// The correction is a second dp4a against a 0/1 mask, so the result stays exact.
// This matters: the VAE decoder packs attention probabilities into u8 (values up
// to 255), so the high bit is routinely set - a missing correction would
// silently corrupt the output instead of failing.
__device__ __forceinline__ void mma_m16n8k32_u8s8_sm70(std::int32_t (&d)[4], const std::uint32_t (&a)[4],
                                                      std::uint32_t b0, std::uint32_t b1) {
  const int lane = sm70_lane_id();
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int n0 = 2 * tig;
  const int n1 = n0 + 1;
  std::int32_t acc0 = d[0], acc1 = d[1], acc2 = d[2], acc3 = d[3];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int peer = c & 3;
    const int asrc = 4 * g + peer;
    const int bsrc0 = 4 * n0 + peer;
    const int bsrc1 = 4 * n1 + peer;
    const std::uint32_t a_row = __shfl_sync(0xffffffffu, (c < 4) ? a[0] : a[2], asrc);
    const std::uint32_t a_row8 = __shfl_sync(0xffffffffu, (c < 4) ? a[1] : a[3], asrc);
    const std::uint32_t n0_w = __shfl_sync(0xffffffffu, (c < 4) ? b0 : b1, bsrc0);
    const std::uint32_t n1_w = __shfl_sync(0xffffffffu, (c < 4) ? b0 : b1, bsrc1);
    // 0/1 per byte: 1 exactly where the unsigned A byte has its high bit set.
    const std::uint32_t mask0 = (a_row >> 7) & 0x01010101u;
    const std::uint32_t mask8 = (a_row8 >> 7) & 0x01010101u;
    acc0 = dp4a(acc0, a_row, n0_w);
    acc1 = dp4a(acc1, a_row, n1_w);
    acc2 = dp4a(acc2, a_row8, n0_w);
    acc3 = dp4a(acc3, a_row8, n1_w);
    // Unsigned-A correction: 256 * sum of the signed B bytes the mask selects.
    const std::uint32_t corr0 = static_cast<std::uint32_t>(dp4a(0, mask0, n0_w)) * 256u;
    const std::uint32_t corr1 = static_cast<std::uint32_t>(dp4a(0, mask0, n1_w)) * 256u;
    const std::uint32_t corr2 = static_cast<std::uint32_t>(dp4a(0, mask8, n0_w)) * 256u;
    const std::uint32_t corr3 = static_cast<std::uint32_t>(dp4a(0, mask8, n1_w)) * 256u;
    acc0 = static_cast<std::int32_t>(static_cast<std::uint32_t>(acc0) + corr0);
    acc1 = static_cast<std::int32_t>(static_cast<std::uint32_t>(acc1) + corr1);
    acc2 = static_cast<std::int32_t>(static_cast<std::uint32_t>(acc2) + corr2);
    acc3 = static_cast<std::int32_t>(static_cast<std::uint32_t>(acc3) + corr3);
  }
  d[0] = acc0;
  d[1] = acc1;
  d[2] = acc2;
  d[3] = acc3;
}

// mma.m16n8k16.row.col.f16.f16.f16.f16, emulated with FFMA in fp32.
//
// The hardware accumulates in fp16 (D is an fp16 pair); the emulation
// accumulates in fp32 and rounds once per mma, so it is never less accurate
// than the hardware. Fragment layout is the one of mma_m16n8k16_sm70:
//   d[0] = {D[g][2tig], D[g][2tig+1]}, d[1] = {D[g+8][2tig], D[g+8][2tig+1]}
__device__ __forceinline__ void mma_m16n8k16_f16acc_sm70(std::uint32_t (&d)[2], const std::uint32_t (&a)[4],
                                                        std::uint32_t b0, std::uint32_t b1) {
  float acc[4];
  const __half2 lo0 = *reinterpret_cast<const __half2*>(&d[0]);
  const __half2 lo1 = *reinterpret_cast<const __half2*>(&d[1]);
  acc[0] = __low2float(lo0);
  acc[1] = __high2float(lo0);
  acc[2] = __low2float(lo1);
  acc[3] = __high2float(lo1);
  mma_m16n8k16_sm70<false>(acc, a, b0, b1);
  const __half2 h0 = __floats2half2_rn(acc[0], acc[1]);
  const __half2 h1 = __floats2half2_rn(acc[2], acc[3]);
  d[0] = *reinterpret_cast<const std::uint32_t*>(&h0);
  d[1] = *reinterpret_cast<const std::uint32_t*>(&h1);
}

#endif  // __CUDA_ARCH__ < 750

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t pack_f16x2_scaled(float2 f, float s) {
  const __half2 h = __floats2half2_rn(f.x * s, f.y * s);
  return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  // Volta: no m16n8k16 and no m16n8k8 either - emulate with FFMA.
  mma_m16n8k16_sm70<false>(d, a, b0, b1);
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  // Volta: emulate in fp32 straight from bf16 (no fp16 rounding, no overflow).
  mma_m16n8k16_sm70<true>(d, a, b0, b1);
#else
  // Turing lacks BF16 MMA; warp-scale operands above 16384 so BF16->FP16 avoids Inf/NaN overflow (>65504).
  const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[0]));
  const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[1]));
  const float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[2]));
  const float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[3]));
  const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0));
  const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1));
  float amax_a = fmaxf(fmaxf(fmaxf(fabsf(fa0.x), fabsf(fa0.y)), fmaxf(fabsf(fa1.x), fabsf(fa1.y))),
                       fmaxf(fmaxf(fabsf(fa2.x), fabsf(fa2.y)), fmaxf(fabsf(fa3.x), fabsf(fa3.y))));
  float amax_b = fmaxf(fmaxf(fabsf(fb0.x), fabsf(fb0.y)), fmaxf(fabsf(fb1.x), fabsf(fb1.y)));
  if (__any_sync(0xffffffffu, amax_a > 16384.f || amax_b > 16384.f)) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, mask));
      amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, mask));
    }
    const bool sca = amax_a > 16384.f;
    const bool scb = amax_b > 16384.f;
    const float sa = sca ? (16384.f / amax_a) : 1.f;
    const float sb = scb ? (16384.f / amax_b) : 1.f;
    const float inv_a = sca ? (amax_a * (1.f / 16384.f)) : 1.f;
    const float inv_b = scb ? (amax_b * (1.f / 16384.f)) : 1.f;
    const uint32_t ha[4] = {pack_f16x2_scaled(fa0, sa), pack_f16x2_scaled(fa1, sa),
                            pack_f16x2_scaled(fa2, sa), pack_f16x2_scaled(fa3, sa)};
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k16_f16(t, ha, pack_f16x2_scaled(fb0, sb), pack_f16x2_scaled(fb1, sb));
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = fmaf(t[i] * inv_a, inv_b, d[i]);
    return;
  }
  const uint32_t ha[4] = {pack_f16x2_scaled(fa0, 1.f), pack_f16x2_scaled(fa1, 1.f),
                          pack_f16x2_scaled(fa2, 1.f), pack_f16x2_scaled(fa3, 1.f)};
  mma_m16n8k16_f16(d, ha, pack_f16x2_scaled(fb0, 1.f), pack_f16x2_scaled(fb1, 1.f));
#endif
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); volatile stops sm_120 fragment hoisting spills.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  // Volta: no INT8 tensor core - dp4a is the only integer dot product.
  mma_m16n8k32_s8_sm70(d, a, b0, b1);
#else
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[2]), "r"(b1));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[2]), "+r"(d[3])
               : "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[2]), "+r"(d[3])
               : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_sat(int32_t (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  // Volta: dp4a emulation + the satfinite clamp the Turing instruction applies.
  mma_m16n8k32_s8_sm70(d, a, b0, b1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    d[i] = max(-2147483647 - 1, min(2147483647, d[i]));
  }
#else
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[3]), "r"(b1));
#endif
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  ldmatrix_x2_sm70(r, addr);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr)
               : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
  ldmatrix_x2(r, smem_addr(smem_ptr));
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  ldmatrix_x4_sm70(r, addr);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
  ldmatrix_x4_trans_sm70(r, addr);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t load_u32_partial(const void* gmem_src, int off, int src_bytes) {
  const auto* s = static_cast<const uint8_t*>(gmem_src);
  uint32_t w = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (off + i < src_bytes) w |= static_cast<uint32_t>(s[off + i]) << (i * 8);
  }
  return w;
}
#endif

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (src_bytes >= 16) {
    v = *static_cast<const uint4*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint4(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes),
                   load_u32_partial(gmem_src, 8, src_bytes), load_u32_partial(gmem_src, 12, src_bytes));
  }
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
  cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes = 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint32_t v = 0u;
  if (src_bytes >= 4) v = *static_cast<const uint32_t*>(gmem_src);
  else if (src_bytes > 0) v = load_u32_partial(gmem_src, 0, src_bytes);
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_dst), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(uint32_t smem_dst, const void* gmem_src, int src_bytes = 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint2 v = make_uint2(0u, 0u);
  if (src_bytes >= 8) {
    v = *static_cast<const uint2*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint2(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes));
  }
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(smem_dst), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
               :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
               : "memory");
#else
  *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
#endif
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
  return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace tela::kernels
