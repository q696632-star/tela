// Pure-C CUDA ABI for standalone Sfumato/Tela W4A4 and W4A8 kernels (zero libtorch / zero Python / zero nvcc for ComfyUI).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef TELA_W4A4_BUILDING_SHARED
#    define TELA_W4A4_API __declspec(dllexport)
#  else
#    define TELA_W4A4_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define TELA_W4A4_API __attribute__((visibility("default")))
#  else
#    define TELA_W4A4_API
#  endif
#endif

#define TELA_W4A4_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

TELA_W4A4_API uint32_t tela_w4a4_abi_version(void);
TELA_W4A4_API const char* tela_w4a4_last_error(void);

// Minimum device scratch bytes required by tela_w4a4_linear(m, k, rank, group_size).
TELA_W4A4_API size_t tela_w4a4_scratch_bytes(int m, int k, int rank, int group_size);

// Quantize BF16 activations [m, k] with RMS SmoothQuant + Hadamard H_g + fused BF16 lora_down [rank, k].
// Returns 0 on success, non-zero on error (check tela_w4a4_last_error()).
TELA_W4A4_API int tela_w4a4_quantize_down(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                                          void* q_u8, void* x_scale_f16, void* lora_t_bf16,
                                          int m, int k, int rank, int group_size, void* cuda_stream);

// W4A4 INT4 GEMM + fused BF16 low-rank SVD epilogue + optional BF16 bias -> BF16 [m, n].
TELA_W4A4_API int tela_w4a4_gemm(const void* q_u8, const void* x_scale_f16, const void* lora_t_bf16,
                                 const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                                 const void* bias_bf16, void* out_bf16,
                                 int m, int n, int k, int rank, int group_size, void* cuda_stream);

// One-shot W4A4 linear layer (quantize_down + gemm using caller-provided GPU scratch buffer).
TELA_W4A4_API int tela_w4a4_linear(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                                   const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                                   const void* bias_bf16, void* out_bf16, void* scratch, size_t scratch_bytes,
                                   int m, int n, int k, int rank, int group_size, void* cuda_stream);

// Minimum device scratch bytes required by tela_w4a8_linear(m, k, rank, group_size).
TELA_W4A4_API size_t tela_w4a8_scratch_bytes(int m, int k, int rank, int group_size);

// One-shot W4A8 linear layer (s8 activations x packed s4 weights + fused BF16 SVD residual + optional BF16 bias).
// Shares exact argument layout and SVDQuant weight tensors with tela_w4a4_linear for drop-in W4A4/W4A8 switching.
TELA_W4A4_API int tela_w4a8_linear(const void* x_bf16, const void* smooth_bf16, const void* lora_down_bf16,
                                   const void* w_u8, const void* w_scale_f16, const void* lora_up_bf16,
                                   const void* bias_bf16, void* out_bf16, void* scratch, size_t scratch_bytes,
                                   int m, int n, int k, int rank, int group_size, void* cuda_stream);

#ifdef __cplusplus
}
#endif
