#pragma once

#include "kernels/flash/flash.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_fp16.h>

#include <cstddef>

namespace tela::nn {

namespace detail {
inline flash::Args make_qkv_args(Tensor<__nv_bfloat16> qkv, Tensor<__nv_bfloat16> out,
                                 std::size_t k_off, std::size_t v_off, int row_stride, int head_stride,
                                 int q_heads, int kv_heads, int head_dim, const float2* rope,
                                 int rope_pairs) noexcept {
  flash::Args a{};
  a.q = qkv.data;
  a.k = qkv.data ? qkv.data + k_off : nullptr;
  a.v = qkv.data ? qkv.data + v_off : nullptr;
  a.row_stride = row_stride;
  a.head_stride = head_stride;
  a.rows = qkv.rows;
  a.q_heads = q_heads;
  a.kv_heads = kv_heads;
  a.head_dim = head_dim;
  a.rope = rope;
  a.rope_pairs = (rope && rope_pairs < 0) ? (head_dim / 2) : (rope ? rope_pairs : 0);
  a.mask = flash::Mask::full;
  a.out = out.data;
  return a;
}
}

inline flash::Args packed_qkv(Tensor<__nv_bfloat16> qkv, Tensor<__nv_bfloat16> out, int q_heads,
                              int kv_heads, int head_dim, const float2* rope = nullptr,
                              int rope_pairs = -1) noexcept {
  const std::size_t hd = std::size_t(head_dim);
  return detail::make_qkv_args(qkv, out, std::size_t(q_heads) * hd,
                               std::size_t(q_heads + kv_heads) * hd,
                               (q_heads + 2 * kv_heads) * head_dim, head_dim, q_heads, kv_heads,
                               head_dim, rope, rope_pairs);
}

inline flash::Args interleaved_qkv(Tensor<__nv_bfloat16> qkv, Tensor<__nv_bfloat16> out, int heads,
                                   int head_dim, const float2* rope = nullptr,
                                   int rope_pairs = -1) noexcept {
  const std::size_t hd = std::size_t(head_dim);
  return detail::make_qkv_args(qkv, out, hd, 2 * hd, heads * 3 * head_dim, 3 * head_dim, heads,
                               heads, head_dim, rope, rope_pairs);
}

inline flash::Args interleaved_qkv(Tensor<__half> qkv, Tensor<__half> out, int heads,
                                   int head_dim, const float2* rope = nullptr,
                                   int rope_pairs = -1) noexcept {
  auto qkv_b = qkv.view_as<__nv_bfloat16>(qkv.rows, qkv.cols);
  auto out_b = out.view_as<__nv_bfloat16>(out.rows, out.cols);
  return interleaved_qkv(qkv_b, out_b, heads, head_dim, rope, rope_pairs).as_fp16();
}

inline void attend(Ctx& c, const flash::Args& args) {
  if (!c.is_measuring()) flash::attend(args, c.stream);
}

}
