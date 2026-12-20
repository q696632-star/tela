#include "tela/w4a4_c.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace tela::linear;
using namespace tela::linear::int4::detail;

thread_local std::string g_last_error;

int set_error(const std::string& msg) {
  g_last_error = msg;
  return -1;
}

bool is_valid_group(int g) { return g == 64 || g == 128 || g == 256; }

void validate_common_dims(const char* tag, int m, int k, int rank, int group_size) {
  if (m < 0) throw std::invalid_argument(std::string(tag) + ": m must be >= 0");
  if (k <= 0) throw std::invalid_argument(std::string(tag) + ": k must be > 0");
  if (!is_valid_group(group_size))
    throw std::invalid_argument(std::string(tag) + ": unsupported group_size " + std::to_string(group_size) +
                                " (expected 64, 128, or 256)");
  if (k % group_size != 0)
    throw std::invalid_argument(std::string(tag) + ": k (" + std::to_string(k) +
                                ") must be divisible by group_size (" + std::to_string(group_size) + ")");
  if (rank < 0 || rank > tela::linear::int4::max_rank || (rank % 8) != 0)
    throw std::invalid_argument(std::string(tag) + ": invalid rank " + std::to_string(rank) +
                                " (must be 0..64, multiple of 8)");
}

void check_aligned(const char* fn, std::initializer_list<std::pair<const char*, const void*>> bufs) {
  for (const auto& [name, ptr] : bufs) {
    if (ptr && (reinterpret_cast<std::uintptr_t>(ptr) & 15u) != 0)
      throw std::invalid_argument(std::string(fn) + ": " + name + " must be 16-byte aligned");
  }
}

bool is_bump_layout(const void* q_u8, const void* x_scale_f16, const void* lora_t_bf16, int m, int k, int rank,
                    int group_size) {
  const auto* base = static_cast<const std::uint8_t*>(q_u8);
  const std::size_t off_scale = tela::round_up(std::size_t(m) * (k / 2), std::size_t(128));
  if (static_cast<const std::uint8_t*>(x_scale_f16) != base + off_scale) return false;
  if (rank == 0) return true;
  const int stride = align_stride(m);
  const std::size_t off_lora = tela::round_up(off_scale + std::size_t(k / group_size) * stride * sizeof(__half), std::size_t(128));
  return static_cast<const std::uint8_t*>(lora_t_bf16) == base + off_lora;
}

template <bool IsW4A8>
size_t scratch_bytes_impl(int m, int k, int rank, int group_size) {
  constexpr const char* kTag = IsW4A8 ? "tela_w4a8" : "tela_w4a4";
  g_last_error.clear();
  try {
    validate_common_dims(kTag, m, k, rank, group_size);
    if (m == 0) return 0;
    if constexpr (IsW4A8)
      return w4a8::coded_bytes(Input::plain, m, k, rank, group_size);
    else
      return tela::linear::int4::coded_bytes(Input::plain, m, k, rank, group_size);
  } catch (const std::exception& e) {
    g_last_error = e.what();
    return 0;
  } catch (...) {
    g_last_error = std::string(kTag) + "_scratch_bytes: unknown error";
    return 0;
  }
}

template <bool IsW4A8>
int run_quant_linear(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                const void* bias_bf16, void* out_bf16, void* scratch, size_t scratch_bytes,
                int m, int n, int k, int rank, int group_size, void* cuda_stream) {
  constexpr const char* kTag = IsW4A8 ? "tela_w4a8" : "tela_w4a4";
  constexpr const char* kFn = IsW4A8 ? "tela_w4a8_linear" : "tela_w4a4_linear";
  g_last_error.clear();
  try {
    validate_common_dims(kTag, m, k, rank, group_size);
    if (n <= 0 || (n % 8) != 0)
      throw std::invalid_argument(std::string(kFn) + ": n (" + std::to_string(n) + ") must be > 0 and divisible by 8");
    if (m == 0) return 0;
    const std::size_t need = IsW4A8 ? w4a8::coded_bytes(Input::plain, m, k, rank, group_size)
                                    : tela::linear::int4::coded_bytes(Input::plain, m, k, rank, group_size);
    if (!scratch || scratch_bytes < need)
      throw std::invalid_argument(std::string(kFn) + ": scratch_bytes (" + std::to_string(scratch_bytes) +
                                  ") < required (" + std::to_string(need) + ")");
    if (!x_bf16 || !w_u8 || !w_scale_f16 || !out_bf16)
      throw std::invalid_argument(std::string(kFn) + ": required buffer pointer is null");
    if (rank > 0 && (!lora_down_bf16 || !lora_up_bf16))
      throw std::invalid_argument(std::string(kFn) + ": lora_down_bf16 and lora_up_bf16 must be non-null when rank > 0");
    check_aligned(kFn, {{"x_bf16", x_bf16}, {"smooth_bf16", smooth_bf16}, {"lora_down_bf16", lora_down_bf16},
                        {"w_u8", w_u8}, {"w_scale_f16", w_scale_f16}, {"lora_up_bf16", lora_up_bf16},
                        {"bias_bf16", bias_bf16}, {"out_bf16", out_bf16}, {"scratch", scratch}});

    Weight w{};
    w.codes = const_cast<void*>(w_u8);
    w.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
    w.rows = n;
    w.cols = k;
    w.w_scale = static_cast<const __half*>(w_scale_f16);
    w.lora_up = static_cast<const __nv_bfloat16*>(lora_up_bf16);
    w.lora_down = static_cast<const __nv_bfloat16*>(lora_down_bf16);
    w.smooth_scale = static_cast<const __nv_bfloat16*>(smooth_bf16);
    w.rank = rank;
    w.group_size = group_size;

    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* y = static_cast<__nv_bfloat16*>(out_bf16);
    if constexpr (IsW4A8) {
      const Coded coded = w4a8::quantize(Input::plain, x, m, k, w, scratch, stream);
      w4a8::multiply(coded, w, y, stream);
    } else {
      const Coded coded = tela::linear::int4::quantize(Input::plain, x, m, k, w, scratch, stream);
      tela::linear::int4::multiply(coded, w, y, stream);
    }
    return 0;
  } catch (const std::exception& e) {
    return set_error(e.what());
  } catch (...) {
    return set_error(std::string(kFn) + ": unknown error");
  }
}

}

extern "C" {

uint32_t tela_w4a4_abi_version(void) { return TELA_W4A4_ABI_VERSION; }
const char* tela_w4a4_last_error(void) { return g_last_error.c_str(); }

size_t tela_w4a4_scratch_bytes(int m, int k, int rank, int group_size) {
  return scratch_bytes_impl<false>(m, k, rank, group_size);
}

size_t tela_w4a8_scratch_bytes(int m, int k, int rank, int group_size) {
  return scratch_bytes_impl<true>(m, k, rank, group_size);
}

int tela_w4a4_quantize_down(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                            void* q_u8, void* x_scale_f16, void* lora_t_bf16,
                            int m, int k, int rank, int group_size, void* cuda_stream) {
  g_last_error.clear();
  try {
    validate_common_dims("tela_w4a4", m, k, rank, group_size);
    if (m == 0) return 0;
    if (!x_bf16 || !q_u8 || !x_scale_f16)
      throw std::invalid_argument("tela_w4a4_quantize_down: x_bf16, q_u8, and x_scale_f16 must be non-null");
    if (rank > 0 && (!lora_down_bf16 || !lora_t_bf16))
      throw std::invalid_argument("tela_w4a4_quantize_down: lora_down_bf16 and lora_t_bf16 must be non-null when rank > 0");
    check_aligned("tela_w4a4_quantize_down",
                  {{"x_bf16", x_bf16}, {"smooth_bf16", smooth_bf16}, {"lora_down_bf16", lora_down_bf16},
                   {"q_u8", q_u8}, {"x_scale_f16", x_scale_f16}, {"lora_t_bf16", lora_t_bf16}});

    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    Weight w{};
    w.cols = k;
    w.smooth_scale = static_cast<const __nv_bfloat16*>(smooth_bf16);
    w.lora_down = static_cast<const __nv_bfloat16*>(lora_down_bf16);
    w.rank = rank;
    w.group_size = group_size;

    if (is_bump_layout(q_u8, x_scale_f16, lora_t_bf16, m, k, rank, group_size)) {
      tela::linear::int4::quantize(Input::plain, static_cast<const __nv_bfloat16*>(x_bf16), m, k, w, q_u8, stream);
      return 0;
    }

    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    launch_quantize_act(x, w.smooth_scale, static_cast<std::uint8_t*>(q_u8), static_cast<__half*>(x_scale_f16), m, k,
                        align_stride(m), group_size, stream);

    if (rank > 0) run_lora_down(x, w, m, static_cast<__nv_bfloat16*>(lora_t_bf16), stream);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e.what());
  } catch (...) {
    return set_error("tela_w4a4_quantize_down: unknown error");
  }
}

int tela_w4a4_gemm(const void* q_u8, const void* x_scale_f16, const void* lora_t_bf16,
                   const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                   const void* bias_bf16, void* out_bf16,
                   int m, int n, int k, int rank, int group_size, void* cuda_stream) {
  g_last_error.clear();
  try {
    validate_common_dims("tela_w4a4", m, k, rank, group_size);
    if (n <= 0 || (n % 8) != 0)
      throw std::invalid_argument("tela_w4a4_gemm: n (" + std::to_string(n) + ") must be > 0 and divisible by 8");
    if (m == 0) return 0;
    if (!q_u8 || !x_scale_f16 || !w_u8 || !w_scale_f16 || !out_bf16)
      throw std::invalid_argument("tela_w4a4_gemm: required buffer pointer is null");
    if (rank > 0 && (!lora_t_bf16 || !lora_up_bf16))
      throw std::invalid_argument("tela_w4a4_gemm: lora_t_bf16 and lora_up_bf16 must be non-null when rank > 0");
    check_aligned("tela_w4a4_gemm",
                  {{"q_u8", q_u8}, {"x_scale_f16", x_scale_f16}, {"lora_t_bf16", lora_t_bf16},
                   {"w_u8", w_u8}, {"w_scale_f16", w_scale_f16}, {"lora_up_bf16", lora_up_bf16},
                   {"bias_bf16", bias_bf16}, {"out_bf16", out_bf16}});

    Coded x{};
    x.codes = q_u8;
    x.rows = m;
    x.cols = k;
    x.group_scale = static_cast<const __half*>(x_scale_f16);
    x.lora_t = static_cast<const __nv_bfloat16*>(lora_t_bf16);
    x.scale_stride = align_stride(m);
    x.rank = rank;
    x.group_size = group_size;

    Weight w{};
    w.codes = const_cast<void*>(w_u8);
    w.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
    w.rows = n;
    w.cols = k;
    w.w_scale = static_cast<const __half*>(w_scale_f16);
    w.lora_up = static_cast<const __nv_bfloat16*>(lora_up_bf16);
    w.rank = rank;
    w.group_size = group_size;

    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    tela::linear::int4::multiply(x, w, static_cast<__nv_bfloat16*>(out_bf16), stream);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e.what());
  } catch (...) {
    return set_error("tela_w4a4_gemm: unknown error");
  }
}

int tela_w4a4_linear(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                     const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                     const void* bias_bf16, void* out_bf16, void* scratch, size_t scratch_bytes,
                     int m, int n, int k, int rank, int group_size, void* cuda_stream) {
  return run_quant_linear<false>(x_bf16, smooth_bf16, lora_down_bf16, w_u8, w_scale_f16, lora_up_bf16, bias_bf16,
                                 out_bf16, scratch, scratch_bytes, m, n, k, rank, group_size, cuda_stream);
}

int tela_w4a8_linear(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                     const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                     const void* bias_bf16, void* out_bf16, void* scratch, size_t scratch_bytes,
                     int m, int n, int k, int rank, int group_size, void* cuda_stream) {
  return run_quant_linear<true>(x_bf16, smooth_bf16, lora_down_bf16, w_u8, w_scale_f16, lora_up_bf16, bias_bf16,
                                out_bf16, scratch, scratch_bytes, m, n, k, rank, group_size, cuda_stream);
}

}
