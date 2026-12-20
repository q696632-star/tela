// ============================================================
// ATen/cuda/detail/UnpackRaw.cuh 最小桩
//
// flash-attn 的 philox_unpack.cuh 只 include 这个头，实质是为了拿到
// at::cuda::philox::unpack()。我们禁用 dropout，这个函数只需要返回一个
// 固定值即可。
//
// at::PhiloxCudaState 定义在同目录的 CUDAGeneratorImpl.h。
// ============================================================
#pragma once

#include <ATen/cuda/CUDAGeneratorImpl.h>

#include <cstdint>
#include <tuple>

namespace at {
namespace cuda {
namespace philox {

// flash_fwd_sparse_kernel.h: `auto seed_offset = at::cuda::philox::unpack(params.philox_args);`
// 返回值被 std::get<0>/std::get<1> 取用，所以必须是 2 元 tuple。
//
// 必须是 __host__ __device__：这行代码在 __device__ kernel 里执行。
//
// 用 std::tuple 的直接构造（而非 make_tuple）：C++20 起 tuple 的构造是 constexpr，
// 配合 --expt-relaxed-constexpr 才能在 device 代码里用。
inline __host__ __device__ std::tuple<uint64_t, uint64_t> unpack(const at::PhiloxCudaState &state) {
  return std::tuple<uint64_t, uint64_t>(state.seed, state.offset);
}

}  // namespace philox
}  // namespace cuda
}  // namespace at
