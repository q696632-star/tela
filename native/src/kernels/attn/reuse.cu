#include "kernels/attn/reuse.h"
#include "kernels/attn/rows.cuh"

#include "core/check.h"
#include "core/math.h"

namespace tela::attn {
namespace {

constexpr int warps = 8;

__global__ void __launch_bounds__(warps * 32)
    extract_kv_kernel(const Source src, int active_rows, int heads, std::size_t rh, std::int8_t* base) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= heads) return;
  const int e = active_rows + r;
  float kx[4], vx[4];
  load_head_row(src.k, src.k_norm, src, e, h, lane, kx);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane), vx);
  store_reuse_kv_row(base, rh, std::size_t(r) * heads + h, lane, kx, vx);
}

__global__ void __launch_bounds__(warps * 32)
    fill_qkv_tail_kernel(int active_rows, int heads, std::size_t rh, const std::int8_t* base, __nv_bfloat16* qkv) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= heads) return;
  const int e = active_rows + r;
  const long long width = 1LL * heads * head_dim;
  const long long row_base = e * 3 * width + h * head_dim + 4 * lane;
  const std::size_t row_idx = std::size_t(r) * heads + h;
  float kx[4], vx[4];
  load_reuse_kv_part(base, rh, row_idx, 0, lane, kx);
  load_reuse_kv_part(base, rh, row_idx, 1, lane, vx);
  *reinterpret_cast<uint2*>(qkv + row_base) = make_uint2(0u, 0u);
  *reinterpret_cast<uint2*>(qkv + row_base + width) = pack_bf16x4(kx);
  *reinterpret_cast<uint2*>(qkv + row_base + 2 * width) = pack_bf16x4(vx);
}

__global__ void __launch_bounds__(256)
    compact_perm_kernel(const std::int32_t* key_perm, const std::int32_t* order, int rows, int sparse_rows,
                        int active_rows, std::int32_t* query_perm) {
  constexpr int threads = 256, nwarps = threads / 32;
  __shared__ int warp_active[nwarps], warp_inactive[nwarps];
  __shared__ int total_active;
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const std::int32_t* kp = key_perm + std::size_t(h) * sparse_rows;
  const std::int32_t* ord = order + std::size_t(h) * rows;
  std::int32_t* qp = query_perm + std::size_t(h) * sparse_rows;

  int count = 0;
  for (int i = tid; i < sparse_rows; i += threads) count += ord[kp[i]] < active_rows;
#pragma unroll
  for (int o = 16; o; o >>= 1) count += __shfl_xor_sync(0xffffffffu, count, o);
  if (lane == 0) warp_active[warp] = count;
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    for (int w = 0; w < nwarps; ++w) sum += warp_active[w];
    total_active = sum;
  }
  __syncthreads();

  int active_base = 0, inactive_base = total_active;
  const unsigned lower_mask = (1u << lane) - 1u;
  for (int base = 0; base < sparse_rows; base += threads) {
    const int i = base + tid;
    const bool valid = i < sparse_rows;
    const std::int32_t p = valid ? kp[i] : 0;
    const bool active = valid && ord[p] < active_rows;
    const bool inactive = valid && !active;
    const unsigned amask = __ballot_sync(0xffffffffu, active);
    const unsigned imask = __ballot_sync(0xffffffffu, inactive);
    if (lane == 0) {
      warp_active[warp] = __popc(amask);
      warp_inactive[warp] = __popc(imask);
    }
    __syncthreads();
    int a_off = active_base + __popc(amask & lower_mask);
    int i_off = inactive_base + __popc(imask & lower_mask);
    for (int w = 0; w < warp; ++w) a_off += warp_active[w], i_off += warp_inactive[w];
    if (active) qp[a_off] = p;
    else if (inactive) qp[i_off] = p;
    for (int w = 0; w < nwarps; ++w) active_base += warp_active[w], inactive_base += warp_inactive[w];
    __syncthreads();
  }
}

}

void extract_reuse_kv(const Source& src, int active_rows, int rows, int heads, __nv_bfloat16* reuse_kv,
                      cudaStream_t stream) {
  const int reusable = rows - active_rows;
  if (reusable <= 0) return;
  const std::size_t rh = std::size_t(reusable) * heads;
  extract_kv_kernel<<<dim3(reusable, div_up(heads, warps)), warps * 32, 0, stream>>>(
      src, active_rows, heads, rh, reinterpret_cast<std::int8_t*>(reuse_kv));
  CUDA_CHECK(cudaGetLastError());
}

void fill_reuse_qkv(const Source&, int active_rows, int rows, int heads, const __nv_bfloat16* reuse_kv,
                    __nv_bfloat16* qkv, cudaStream_t stream) {
  const int reusable = rows - active_rows;
  if (reusable <= 0) return;
  const std::size_t rh = std::size_t(reusable) * heads;
  fill_qkv_tail_kernel<<<dim3(reusable, div_up(heads, warps)), warps * 32, 0, stream>>>(
      active_rows, heads, rh, reinterpret_cast<const std::int8_t*>(reuse_kv), qkv);
  CUDA_CHECK(cudaGetLastError());
}

void compact_query_permutation(const std::int32_t* key_permutation, const std::int32_t* order, int rows,
                               int sparse_rows, int heads, int active_rows, std::int32_t* query_permutation,
                               cudaStream_t stream) {
  if (sparse_rows <= 0 || heads <= 0) return;
  compact_perm_kernel<<<heads, 256, 0, stream>>>(key_permutation, order, rows, sparse_rows, active_rows,
                                                 query_permutation);
  CUDA_CHECK(cudaGetLastError());
}

}
