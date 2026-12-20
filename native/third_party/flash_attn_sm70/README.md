# third_party/flash_attn_sm70 —— FA2 sm70 稀疏内核（只读依赖）

本目录是 **ComfyUI 插件公开的 FlashAttention-2 稀疏内核源码**的拷贝，
用于 sm_70（Tesla V100, 32 GB）上的 fp16 attention。

> 只读依赖：不要修改这里的文件。改内核请回上游插件仓库。

## 来源

| 内容 | 源路径（NAS 工作区） | 许可 |
|---|---|---|
| `src/*.h` + `src/flash_fwd_sparse_hdim128_sm70.cu` | `/vol2/1000/AI/tela-sm70/src/solattn/native/csrc/flash_attn/src/` | Tri Dao 的 flash-attention（BSD-3-Clause） |
| `cutlass/include/**` | `/vol2/1000/AI/tela-sm70/src/solattn/native/third_party/cutlass/include/` | NVIDIA CUTLASS（Apache-2.0，见 `cutlass/LICENSE.txt`） |

拷贝的 FA2 文件是**前向稀疏路径的最小集合**（`flash_bwd_*` 不需要，未拷贝）。

## 为什么自带一份 cutlass（设计文档 §7-R1）

tela 上游自带的 `native/third_party/cutlass` 是 4.x 系，**没有** `cutlass/layout/layout.h`，
FA2 的 `kernel_traits.h:13` 直接 `#include "cutlass/layout/layout.h"` → 编译失败。

所以这里放了插件自带 cutlass 的**依赖闭包**（141 个头文件，约 6.0 MB），
并在 `native/CMakeLists.txt` 里把它的 include 路径放在上游 cutlass **之前**（插件优先）。

### 依赖闭包怎么来的

用与正式构建**完全相同**的编译参数，让 nvcc 输出依赖表，取其中落在 cutlass 目录下的文件：

```bash
nvcc -std=c++20 -M -MT x \
  -DFLASH_NAMESPACE=fa2_tela_sm70 \
  -DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_SOFTCAP \
  -DFLASHATTENTION_DISABLE_LOCAL -DFLASHATTENTION_DISABLE_ALIBI \
  -DFLASHATTENTION_DISABLE_BACKWARD \
  --expt-relaxed-constexpr -include optional \
  -I native/src -I native/include -I native/third_party/flash_attn_sm70/src \
  -isystem native/third_party/flash_attn_sm70/cutlass/include \
  -isystem native/third_party/aten_stub \
  native/third_party/flash_attn_sm70/src/flash_fwd_sparse_hdim128_sm70.cu \
  | tr ' ' '\n' | grep flash_attn_sm70/cutlass | sort -u
```

闭包是**按当前编译开关**算出来的：如果以后启用 alibi / softcap / dropout，
或换 head_dim，需要重跑上面这条命令补齐缺失的头。

完整 cutlass（27 MB）仍在插件树里，需要时可整份拷回来。

## 编译开关

`native/CMakeLists.txt` 的 `tela_attn_sm70` 目标上：

- `-DFLASHATTENTION_DISABLE_DROPOUT` —— dropout 关闭（ATen 桩只需 `PhiloxCudaState`）
- `-DFLASHATTENTION_DISABLE_SOFTCAP` / `_LOCAL` / `_ALIBI` —— 模板分支更少，编译更快
- `-DFLASHATTENTION_DISABLE_BACKWARD` —— 不编译反向
- `--expt-relaxed-constexpr` —— 内核里用了 `std::get` / `std::max`
- `-include optional` —— FA2 的 `utils.h` 用了 `std::optional` 却没 include `<optional>`
