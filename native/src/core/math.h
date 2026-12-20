#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela {

constexpr bool is_pow2(std::size_t value) noexcept { return value != 0 && (value & (value - 1)) == 0; }

template <class T, class U>
constexpr T div_up(T value, U divisor) {
  if constexpr (std::is_signed_v<T>) {
    if (value <= 0) return T(0);
  } else {
    if (value == 0) return T(0);
  }
  const T d = static_cast<T>(divisor);
  return static_cast<T>((value - 1) / d + 1);
}

template <class T, class U>
constexpr T round_up(T value, U multiple) {
  return div_up(value, multiple) * T(multiple);
}

constexpr unsigned blocks_for(std::size_t items, int per_block) { return unsigned(div_up(items, per_block)); }

inline bool overlaps(const void* a, std::size_t ab, const void* b, std::size_t bb) {
  const auto a0 = reinterpret_cast<std::uintptr_t>(a), b0 = reinterpret_cast<std::uintptr_t>(b);
  return a0 < b0 + bb && b0 < a0 + ab;
}

}
