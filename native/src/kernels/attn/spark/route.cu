#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/common/l2.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

namespace tela::attn::spark {
namespace {

constexpr int score_threads = 128;
constexpr int select_threads = 256, select_warps = select_threads / 32;
constexpr int cached_codes_max = 2048;

__global__ void __launch_bounds__(score_threads)
    score_keys(const std::int8_t* centroid, const float* centroid_scale, const std::int8_t* pool_k, const float* pool_scale,
               std::uint16_t* keys, int tiles, int padded) {
  __shared__ __align__(16) std::int8_t pooled[tile * head_dim];
  tela::kernels::pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, qd = lane & 3;
  const int h = blockIdx.y;
  const int q0 = blockIdx.x * tile + warp * 16 + g;
  const int qr[2] = {q0, q0 + 8};
  const bool is_live[2] = {qr[0] < tiles, qr[1] < tiles};

  uint32_t qa[k_chunks][4];
  float qsc[2];
  {
    const int r0 = min(qr[0], tiles - 1), r1 = min(qr[1], tiles - 1);
    const std::int8_t* p0 = centroid + (std::size_t(h) * tiles + r0) * head_dim;
    const std::int8_t* p1 = centroid + (std::size_t(h) * tiles + r1) * head_dim;
#pragma unroll
    for (int kc = 0; kc < k_chunks; ++kc) {
      const int c0 = kc * 32 + qd * 8;
      const uint2 a0 = *reinterpret_cast<const uint2*>(p0 + c0);
      const uint2 a1 = *reinterpret_cast<const uint2*>(p1 + c0);
      qa[kc][0] = a0.x, qa[kc][2] = a0.y;
      qa[kc][1] = a1.x, qa[kc][3] = a1.y;
    }
    qsc[0] = is_live[0] ? centroid_scale[std::size_t(h) * tiles + r0] * k_scale_log2 : 0.f;
    qsc[1] = is_live[1] ? centroid_scale[std::size_t(h) * tiles + r1] * k_scale_log2 : 0.f;
  }

  for (int gs = 0; gs < tiles; gs += tile) {
    __syncthreads();
    for (int idx = tid; idx < tile * (head_dim / 16); idx += score_threads) {
      const int p = idx / (head_dim / 16), c16 = idx % (head_dim / 16);
      copy_async16_cached(pooled + p * k_row + ((c16 ^ swizzle_k(p)) << 4),
                          pool_k + (std::size_t(h) * padded + gs + p) * head_dim + c16 * 16);
    }
    commit_copies();
    wait_copies<0>();
    __syncthreads();

    std::int32_t s_acc[k_score_tiles][4];
    tile_qk(pooled, qa, g, qd, s_acc);
    __syncthreads();
    auto* s_out = reinterpret_cast<__half*>(pooled);
#pragma unroll
    for (int nt = 0; nt < k_score_tiles; ++nt) {
      const int c0 = nt * 8 + qd * 2;
      const float2 ks = *reinterpret_cast<const float2*>(pool_scale + std::size_t(h) * padded + gs + c0);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const __half2 h2 = __floats2half2_rn(static_cast<float>(s_acc[nt][rr * 2]) * qsc[rr] * ks.x,
                                             static_cast<float>(s_acc[nt][rr * 2 + 1]) * qsc[rr] * ks.y);
        *reinterpret_cast<__half2*>(s_out + (warp * 16 + g + rr * 8) * tile + c0) = h2;
      }
    }
    __syncthreads();
    const int q_base = blockIdx.x * tile;
    const bool vec16 = (gs + tile <= tiles) && ((tiles & 7) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(keys) & 15u) == 0);
    if (vec16) {
      const std::uint64_t pol = l2::policy<l2::Evict::first>();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * score_threads;
        const int lr = idx >> 3, lc = (idx & 7) << 3;
        const int gr = q_base + lr;
        if (gr < tiles) {
          l2::st16<l2::Evict::first>(keys + (std::size_t(h) * tiles + gr) * tiles + gs + lc,
                                     *reinterpret_cast<const uint4*>(s_out + lr * tile + lc), pol);
        }
      }
    } else {
      const int rem = min(tile, tiles - gs);
      for (int lr = warp; lr < tile; lr += 4) {
        const int gr = q_base + lr;
        if (gr >= tiles) continue;
        __half* dst = reinterpret_cast<__half*>(keys + (std::size_t(h) * tiles + gr) * tiles + gs);
        const __half* src = s_out + lr * tile;
        const bool aligned4 = (reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0;
        if (aligned4 && (rem & 1) == 0) {
          if (lane * 2 < rem) reinterpret_cast<__half2*>(dst)[lane] = reinterpret_cast<const __half2*>(src)[lane];
        } else {
          if (lane < rem) dst[lane] = src[lane];
          if (lane + 32 < rem) dst[lane + 32] = src[lane + 32];
        }
      }
    }
  }
  tela::kernels::pdl_launch_dependents();
}

__device__ __forceinline__ std::uint16_t ordered(__half x) {
  const std::uint16_t u = __half_as_ushort(x);
  return (u & 0x8000u) ? std::uint16_t(~u) : std::uint16_t(u ^ 0x8000u);
}

__global__ void select_keys(std::uint16_t* keys, std::int32_t* key_count, std::uint32_t* unrouted, int tiles, int topk,
                            int sink_first) {
  __shared__ std::uint16_t s_codes[cached_codes_max];
  __shared__ std::uint32_t hist[256];
  __shared__ int warp_counts[select_warps];
  __shared__ int selected_hi, greater_hi, threshold_code;
  tela::kernels::pdl_wait();

  const int qb = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const std::size_t qs = std::size_t(h) * tiles + qb;
  const int words = (tiles + 31) >> 5;
  std::uint16_t* out = keys + qs * tiles;
  const bool is_dense = qb >= sink_first;

  if (is_dense) {
    for (int kb = tid; kb < tiles; kb += select_threads) out[kb] = std::uint16_t(kb);
    for (int w = tid; w < words; w += select_threads) unrouted[qs * words + w] = 0u;
    if (tid == 0) key_count[qs] = tiles;
    return;
  }

  const __half* scores = reinterpret_cast<const __half*>(keys + qs * tiles);
  const bool cached = sink_first <= cached_codes_max;
  if (cached) {
    for (int kb = tid; kb < sink_first; kb += select_threads) s_codes[kb] = ordered(scores[kb]);
  }
  hist[tid] = 0u;
  __syncthreads();

  auto get_code = [&](int kb) { return cached ? s_codes[kb] : ordered(scores[kb]); };

  for (int kb = tid; kb < sink_first; kb += select_threads) atomicAdd(&hist[get_code(kb) >> 8], 1u);
  __syncthreads();

  auto find_bin = [&](int base_above, auto on_hit) {
    const int bin = 255 - tid;
    const int n = int(hist[bin]);
    int incl = n;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, incl, off);
      if (lane >= off) incl += up;
    }
    if (lane == 31) warp_counts[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int wt = lane < select_warps ? warp_counts[lane] : 0;
#pragma unroll
      for (int off = 1; off < select_warps; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, wt, off);
        if (lane >= off) wt += up;
      }
      if (lane < select_warps) warp_counts[lane] = wt;
    }
    __syncthreads();
    const int after = base_above + (warp > 0 ? warp_counts[warp - 1] : 0) + incl;
    const int before = after - n;
    if (before < topk && after >= topk) on_hit(bin, before);
  };
  if (tid == 0) selected_hi = 0, greater_hi = 0;
  __syncthreads();
  find_bin(0, [&](int bin, int before) {
    selected_hi = bin;
    greater_hi = before;
  });
  __syncthreads();
  hist[tid] = 0u;
  __syncthreads();
  for (int kb = tid; kb < sink_first; kb += select_threads) {
    const std::uint16_t code = get_code(kb);
    if ((code >> 8) == selected_hi) atomicAdd(&hist[code & 255], 1u);
  }
  __syncthreads();
  const int hi_above = greater_hi;
  if (tid == 0) threshold_code = selected_hi << 8;
  __syncthreads();
  find_bin(hi_above, [&](int bin, int before) {
    threshold_code = (selected_hi << 8) | bin;
    greater_hi = before;
  });
  __syncthreads();

  const int ties_left = max(0, topk - greater_hi);
  const int thresh = threshold_code;
  int ties_before = 0, out_offset = 0;
  for (int chunk_base = 0; chunk_base < tiles; chunk_base += select_threads) {
    const int kb = chunk_base + tid;
    const int code = kb < sink_first ? int(get_code(kb)) : 0;
    const bool is_gt = kb < tiles && (kb >= sink_first || code > thresh);
    const bool is_eq = kb < sink_first && code == thresh;

    const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
    const int eq_lane = __popc(eq_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_counts[warp] = __popc(eq_mask);
    __syncthreads();
    int eq_base = 0, eq_total = 0;
#pragma unroll
    for (int w = 0; w < select_warps; ++w) {
      if (w < warp) eq_base += warp_counts[w];
      eq_total += warp_counts[w];
    }
    const bool is_exact = kb < tiles && (is_gt || (is_eq && (ties_before + eq_base + eq_lane < ties_left)));
    ties_before += eq_total;

    const uint32_t un_mask = __ballot_sync(0xffffffffu, kb < tiles && !is_exact);
    if (lane == 0 && chunk_base + warp * 32 < tiles) unrouted[qs * words + (chunk_base >> 5) + warp] = un_mask;
    __syncthreads();

    const uint32_t ex_mask = __ballot_sync(0xffffffffu, is_exact);
    const int ex_lane = __popc(ex_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_counts[warp] = __popc(ex_mask);
    __syncthreads();
    int ex_base = 0, ex_total = 0;
#pragma unroll
    for (int w = 0; w < select_warps; ++w) {
      if (w < warp) ex_base += warp_counts[w];
      ex_total += warp_counts[w];
    }
    if (is_exact) out[out_offset + ex_base + ex_lane] = std::uint16_t(kb);
    out_offset += ex_total;
    __syncthreads();
  }
  if (tid == 0) key_count[qs] = out_offset;
  tela::kernels::pdl_launch_dependents();
}

}

void route(const Dims& dims, const Buffers& b, cudaStream_t stream) {
  score_keys<<<dim3(div_up(dims.tiles, tile), dims.heads), score_threads, 0, stream>>>(
      b.centroid, b.centroid_scale, b.pool_k, b.pool_scale, b.keys, dims.tiles, dims.padded);
  CUDA_CHECK(cudaGetLastError());
  select_keys<<<dim3(dims.tiles, dims.heads), select_threads, 0, stream>>>(b.keys, b.key_count, b.unrouted, dims.tiles, dims.topk,
                                                                           dims.sink_first);
  CUDA_CHECK(cudaGetLastError());
}

}
