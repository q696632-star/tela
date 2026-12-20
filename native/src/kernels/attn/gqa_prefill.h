#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tela::kernels {

struct GqaPrefill {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  __nv_bfloat16* out = nullptr;
  int tokens = 0, kv_len = 0, pos0 = 0;
  int q_heads = 0, kv_heads = 0, head_dim = 256;
  float attn_scale = 0.f;
  bool causal = true;
  int window_size = 0;
  float softcap = 0.f;
};

void gqa_prefill(const GqaPrefill& a, cudaStream_t stream);

}
