// sm_70 fp16 attention —— **没有 sm_70 后端时的占位实现**（PR3）。
//
// 这个文件**总是**编进 tela_kernels（`.cpp` 不会被 sm70 目标的 glob 排除），
// 保证 `attn::attend()` 里对 `sol::attend_sol` 的引用在**任何**构建配置下都能链接：
//
//   * 没开 TELA_SM70_ATTN → 本文件提供抛错版本：用户选到 Path::mma_f16 时
//     得到一句明确的错误，而不是链接失败或静默走错路径。
//   * 开了 TELA_SM70_ATTN → tela_kernels 会带上 TELA_HAVE_SM70_ATTN=1，
//     本文件被编译成空 TU，真正的实现在 arch 70 的目标里
//     （src/kernels/attn/sol/attend_sol.cu）。

#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"

#include <stdexcept>

#ifndef TELA_HAVE_SM70_ATTN

namespace tela::attn::sol {

void attend_sol(const Args&, const Plan&, cudaStream_t) {
  throw std::runtime_error(
      "attn: Path::mma_f16 requires a build with the sm_70 attention backend (configure with "
      "-DTELA_SM70_ATTN=ON)");
}

}  // namespace tela::attn::sol

#endif  // !TELA_HAVE_SM70_ATTN
