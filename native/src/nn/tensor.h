#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::nn {

namespace detail {
[[noreturn]] void throw_oob(const char* op, std::int64_t r0, std::int64_t n, int rows);
[[noreturn]] void throw_bad_view(std::size_t got_bytes, std::size_t want_bytes);
[[noreturn]] void throw_bad_slice(const char* msg);
}

template <class T>
struct Tensor {
  T* data = nullptr;
  int rows = 0;
  int cols = 0;

  constexpr bool empty() const noexcept { return rows <= 0 || cols <= 0; }
  constexpr bool has_data() const noexcept { return data != nullptr; }
  constexpr std::size_t numel() const noexcept { return std::size_t(rows) * std::size_t(cols); }
  constexpr std::size_t bytes() const noexcept { return numel() * sizeof(T); }
  constexpr T* row(int r) const noexcept { return data + std::size_t(r) * std::size_t(cols); }

  Tensor<T> slice(int r0, int n) const {
    if (r0 < 0 || n < 0 || r0 > rows || n > rows - r0) [[unlikely]]
      detail::throw_oob("Tensor::slice", r0, n, rows);
    return {(data == nullptr || n == 0) ? nullptr : row(r0), n, cols};
  }

  template <class U>
  Tensor<U> view_as(int r, int c) const {
    if (r < 0 || c < 0 || rows < 0 || cols < 0) [[unlikely]] detail::throw_bad_view(0, 0);
    const std::size_t want = std::size_t(r) * std::size_t(c) * sizeof(U);
    if (want != bytes()) [[unlikely]] detail::throw_bad_view(bytes(), want);
    return {reinterpret_cast<U*>(data), r, c};
  }

  template <class U = T, std::enable_if_t<!std::is_const_v<U>, int> = 0>
  constexpr operator Tensor<const U>() const noexcept {
    return {data, rows, cols};
  }
};

static_assert(std::is_trivially_copyable_v<Tensor<__nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<Tensor<__nv_bfloat16>>);

struct CodedTensor {
  void* codes = nullptr;
  float* scale = nullptr;
  __half* group_scale = nullptr;
  __nv_bfloat16* lora_t = nullptr;
  std::uint8_t* block_scale = nullptr;
  linear::Format format = linear::Format::bf16;
  linear::Path path = linear::Path::base;
  int rows = 0;
  int cols = 0;
  int scale_stride = 0;
  int group_size = 0;
  int rank = 0;
  int hadamard = 0;
  Tensor<const __nv_bfloat16> plain{};
  linear::Input plain_kind = linear::Input::plain;

  linear::Coded view() const noexcept;
  static CodedTensor at(linear::Format fmt, linear::Path path, void* mem, int rows, int cols,
                        int group = 128, int rank = 0, int hadamard = 0);
  CodedTensor slice(int r0, int n) const;
};

static_assert(std::is_trivially_copyable_v<CodedTensor>);

}
