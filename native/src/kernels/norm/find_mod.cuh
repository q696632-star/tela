#pragma once

#include "kernels/norm/norm.h"

#include <cstdint>

namespace tela::norm {

__device__ __forceinline__ int find_mod(const Range* ranges, int count, const std::int32_t* row_mod, int row) {
  if (row_mod) return row_mod[row];
  for (int r = 0; r < count; ++r)
    if (row >= ranges[r].begin && row < ranges[r].end) return ranges[r].mod;
  return 0;
}

}
