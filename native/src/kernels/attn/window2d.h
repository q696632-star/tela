#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::attn::window2d {

inline constexpr int k_max_planes = 8;

struct Plane {
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  int win_h = 0;
  int win_w = 0;
};

struct Args {
  const __nv_bfloat16* q = nullptr;
  __nv_bfloat16* out = nullptr;
  int t_q = 0;
  int height = 0;
  int width = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  float scale = 0.0f;
  bool clamp = true;

  int num_planes = 0;
  Plane planes[k_max_planes]{};

  const __nv_bfloat16* k_past = nullptr;
  const __nv_bfloat16* v_past = nullptr;
  int past_frames = 0;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  int win_h = 0;
  int win_w = 0;
  int temporal_window = 0;
};

void attend(const Args& args, cudaStream_t stream);

}
