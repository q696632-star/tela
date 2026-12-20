#include "kernels/rope/rope.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::kernels::rope {
namespace {

constexpr int k_block_threads = 256;

__global__ void __launch_bounds__(k_block_threads)
neox_rope_bf16_kernel(__nv_bfloat16* q, __nv_bfloat16* k, int q_heads,
                      int total_heads, int head_dim, int half_dim, int q_row_stride,
                      int k_row_stride, std::int64_t pos_offset,
                      const std::int64_t* __restrict__ positions, int pos_stride,
                      float neg_2_log_theta_over_d, float inv_scale, float yarn_low,
                      float yarn_inv_span, float attn_scale) {
  const int token = static_cast<int>(blockIdx.x);
  const int idx = static_cast<int>(blockIdx.y) * k_block_threads + static_cast<int>(threadIdx.x);
  const int total_pairs = total_heads * half_dim;
  if (idx >= total_pairs) return;

  const int head = idx / half_dim;
  const int pair = idx - head * half_dim;

  const std::int64_t pos =
      positions
          ? ((pos_stride > 0 ? positions[static_cast<std::size_t>(token) * static_cast<std::size_t>(pos_stride)]
                             : (positions[0] + token)) +
             pos_offset)
          : (pos_offset + token);

  const float base_inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
  float inv_freq = base_inv_freq * inv_scale;
  if (yarn_inv_span > 0.0f) {
    const float ramp =
        1.0f - fminf(fmaxf((static_cast<float>(pair) - yarn_low) * yarn_inv_span, 0.0f), 1.0f);
    inv_freq = base_inv_freq * fmaf(ramp, 1.0f - inv_scale, inv_scale);
  }

  float s = 0.0f;
  float c = 0.0f;
  sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);

  const float ce = c * attn_scale;
  const float se = s * attn_scale;
  __nv_bfloat16* vec =
      (head < q_heads)
          ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_row_stride) +
             static_cast<std::size_t>(head) * static_cast<std::size_t>(head_dim))
          : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(k_row_stride) +
             static_cast<std::size_t>(head - q_heads) * static_cast<std::size_t>(head_dim));
  const float x0 = __bfloat162float(vec[pair]);
  const float x1 = __bfloat162float(vec[pair + half_dim]);
  vec[pair] = __float2bfloat16_rn(fmaf(x0, ce, -x1 * se));
  vec[pair + half_dim] = __float2bfloat16_rn(fmaf(x0, se, x1 * ce));
}

}  // namespace

void apply_neox(const Args& args, cudaStream_t stream) {
  TELA_CHECK(args.tokens >= 0, "rope::apply_neox: negative tokens");
  if (args.tokens == 0) return;
  const int head_dim = args.params.head_dim;
  const int rotary_dim = args.params.rotary_dim > 0 ? args.params.rotary_dim : head_dim;
  TELA_CHECK(head_dim > 0 && rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2 == 0),
           "rope::apply_neox: invalid head_dim or rotary_dim");
  TELA_CHECK(args.params.theta > 1.0f && std::isfinite(args.params.theta) &&
               args.params.scale > 0.0f && std::isfinite(args.params.scale),
           "rope::apply_neox: invalid theta or scale");
  TELA_CHECK(args.params.yarn_attn_scale > 0.0f && std::isfinite(args.params.yarn_attn_scale),
           "rope::apply_neox: invalid yarn_attn_scale");
  TELA_CHECK(args.params.yarn_beta_fast > 0.0f && std::isfinite(args.params.yarn_beta_fast) &&
               args.params.yarn_beta_slow > 0.0f && std::isfinite(args.params.yarn_beta_slow),
           "rope::apply_neox: invalid yarn_beta_fast or yarn_beta_slow");
  TELA_CHECK(args.pos_stride >= 0, "rope::apply_neox: negative pos_stride");
  TELA_CHECK(args.q != nullptr && args.q_heads > 0, "rope::apply_neox: invalid q");
  const int active_kv_heads = args.k != nullptr ? args.kv_heads : 0;
  TELA_CHECK(args.k == nullptr || active_kv_heads > 0, "rope::apply_neox: invalid kv_heads");

  const int min_q_stride = args.q_heads * head_dim;
  const int min_k_stride = active_kv_heads * head_dim;
  TELA_CHECK(args.q_row_stride == 0 || args.q_row_stride >= min_q_stride,
           "rope::apply_neox: q_row_stride negative or smaller than q_heads * head_dim");
  TELA_CHECK(args.k == nullptr || args.k_row_stride == 0 || args.k_row_stride >= min_k_stride,
           "rope::apply_neox: k_row_stride negative or smaller than kv_heads * head_dim");

  const int half_dim = rotary_dim / 2;
  const int total_heads = args.q_heads + active_kv_heads;
  const int q_stride = args.q_row_stride > 0 ? args.q_row_stride : min_q_stride;
  const int k_stride = args.k_row_stride > 0 ? args.k_row_stride : min_k_stride;

  const double log_theta = std::log(static_cast<double>(args.params.theta));
  const float neg_2_log_theta_over_d =
      static_cast<float>(-2.0 * log_theta / static_cast<double>(rotary_dim));
  const float inv_scale = 1.0f / args.params.scale;

  float yarn_low = 0.0f;
  float yarn_inv_span = 0.0f;
  if (args.params.orig_max_pos > 0 && args.params.scale > 1.0f) {
    constexpr double k_two_pi = 6.283185307179586476925286766559;
    auto corr_dim = [&](double n_rot) {
      return (static_cast<double>(rotary_dim) *
              std::log(static_cast<double>(args.params.orig_max_pos) / (n_rot * k_two_pi))) /
             (2.0 * log_theta);
    };
    const double lo =
        std::max(0.0, std::floor(corr_dim(static_cast<double>(args.params.yarn_beta_fast))));
    const double hi =
        std::min(static_cast<double>(half_dim - 1),
                 std::ceil(corr_dim(static_cast<double>(args.params.yarn_beta_slow))));
    const double span = (hi > lo) ? (hi - lo) : 1e-3;
    yarn_low = static_cast<float>(lo);
    yarn_inv_span = static_cast<float>(1.0 / span);
  }

  const std::size_t blocks_y = tela::div_up(
      static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(half_dim),
      static_cast<std::size_t>(k_block_threads));
  TELA_CHECK(blocks_y <= 65535u, "rope::apply_neox: grid.y exceeds 65535");
  const dim3 grid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(blocks_y));
  neox_rope_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(
      args.q, args.k, args.q_heads, total_heads, head_dim, half_dim, q_stride, k_stride,
      args.pos_offset, args.positions, args.pos_stride, neg_2_log_theta_over_d, inv_scale,
      yarn_low, yarn_inv_span, args.params.yarn_attn_scale);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels::rope
