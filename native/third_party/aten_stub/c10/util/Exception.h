// ============================================================
// c10/util/Exception.h 最小桩（只为让 c10/cuda/CUDAException.h 能独立存在）。
// ============================================================
#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace c10 {

class Error : public std::runtime_error {
 public:
  explicit Error(const std::string &what) : std::runtime_error(what) {}
};

}  // namespace c10
