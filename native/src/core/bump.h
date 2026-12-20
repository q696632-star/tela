#pragma once

#include "core/math.h"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela {

struct Bump {
  std::byte* base = nullptr;
  std::size_t offset = 0, limit = 0;

  static Bump measure() { return {}; }
  static Bump over(void* data, std::size_t bytes) {
    if (!data) throw std::invalid_argument("bump: null scratch buffer");
    return {static_cast<std::byte*>(data), 0, bytes};
  }

  template <class T = std::byte>
  T* alloc(std::size_t count, std::size_t align = 256) {
    if (!is_pow2(align)) throw std::invalid_argument("bump: alignment must be a power of two");
    if (offset > std::numeric_limits<std::size_t>::max() - (align - 1))
      throw std::overflow_error("bump: alignment overflow");
    const std::size_t at = (offset + (align - 1)) & ~(align - 1);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("bump: size overflow");
    const std::size_t need = count * sizeof(T);
    if (need > std::numeric_limits<std::size_t>::max() - at)
      throw std::overflow_error("bump: offset overflow");
    const std::size_t end = at + need;
    if (base != nullptr && end > limit)
      throw std::runtime_error("bump: scratch overflow (need " + std::to_string(end) + " bytes, have " +
                               std::to_string(limit) + ")");
    offset = end;
    return base != nullptr ? reinterpret_cast<T*>(base + at) : nullptr;
  }

  Bump fork() const { return {base, offset, limit}; }
  void take_max(const Bump& branch) {
    if (branch.offset > offset) offset = branch.offset;
  }
  std::size_t bytes(std::size_t align = 256) const {
    if (!is_pow2(align)) throw std::invalid_argument("bump: alignment must be a power of two");
    if (offset > std::numeric_limits<std::size_t>::max() - (align - 1))
      throw std::overflow_error("bump: alignment overflow");
    return (offset + (align - 1)) & ~(align - 1);
  }
};

}
