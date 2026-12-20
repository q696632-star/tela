#include "models/relayvsr/schedule.h"

#include "core/check.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace tela::models::relayvsr {
namespace {

std::vector<double> axis_omegas(int axis_dim, double theta) {
  const int pairs = axis_dim / 2;
  std::vector<double> out(static_cast<std::size_t>(pairs));
  for (int i = 0; i < pairs; ++i) {
    const double scale = double(2 * i) / double(axis_dim);
    out[static_cast<std::size_t>(i)] = 1.0 / std::pow(theta, scale);
  }
  return out;
}

}

std::vector<int> relay_keyframes(int frames, int interval) {
  TELA_CHECK(frames > 0 && interval > 0, "relay_keyframes: frames and interval must be positive");
  std::vector<int> kf;
  for (int f = 0; f < frames - 1; f += interval) kf.push_back(f);
  kf.push_back(frames - 1);
  return kf;
}

std::pair<int, int> relay_latent_size(int height, int width, int latent_stride) {
  TELA_CHECK(height > 0 && width > 0 && latent_stride > 0, "relay_latent_size: non-positive dims");
  const int stride = latent_stride * 2;
  const int h_lat = ((height + stride - 1) / stride) * 2;
  const int w_lat = ((width + stride - 1) / stride) * 2;
  return {h_lat, w_lat};
}

int relay_chunk_size(int num_keyframes, int hp, int wp) {
  TELA_CHECK(num_keyframes > 0 && hp > 0 && wp > 0, "relay_chunk_size: non-positive dims");
  const int tokens = hp * wp;
  const int chunk = std::max(1, k_wan_chunk_tokens / tokens);
  if (num_keyframes <= chunk + k_wan_cache_keyframes) return num_keyframes;
  return chunk;
}

std::vector<float> sinusoidal_embedding_1d_f32(int dim, float position) {
  TELA_CHECK(dim > 0 && (dim % 2) == 0, "sinusoidal_embedding_1d: dim must be positive even");
  const int half = dim / 2;
  std::vector<float> out(static_cast<std::size_t>(dim));
  const double pos = double(position);
  for (int i = 0; i < half; ++i) {
    const double omega = std::pow(10000.0, -double(i) / double(half));
    const double arg = pos * omega;
    out[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(arg));
    out[static_cast<std::size_t>(half + i)] = static_cast<float>(std::sin(arg));
  }
  return out;
}

std::vector<__nv_bfloat16> sinusoidal_embedding_1d_bf16(int dim, float position) {
  const std::vector<float> f = sinusoidal_embedding_1d_f32(dim, position);
  std::vector<__nv_bfloat16> out(f.size());
  for (std::size_t i = 0; i < f.size(); ++i) out[i] = __float2bfloat16_rn(f[i]);
  return out;
}

std::vector<float2> build_dit_rope_3d(int frames, int hp, int wp) {
  TELA_CHECK(frames > 0 && hp > 0 && wp > 0, "build_dit_rope_3d: non-positive dims");
  const auto om_t = axis_omegas(k_dit_rope_axes[0], k_rope_theta);
  const auto om_h = axis_omegas(k_dit_rope_axes[1], k_rope_theta);
  const auto om_w = axis_omegas(k_dit_rope_axes[2], k_rope_theta);
  const int p_t = int(om_t.size());
  const int p_h = int(om_h.size());
  const int p_w = int(om_w.size());
  const int total_pairs = p_t + p_h + p_w;

  const std::size_t tokens = std::size_t(frames) * hp * wp;
  std::vector<float2> out(tokens * static_cast<std::size_t>(total_pairs));

  std::vector<float2> tab_t(static_cast<std::size_t>(frames) * p_t);
  for (int t = 0; t < frames; ++t) {
    for (int i = 0; i < p_t; ++i) {
      const double a = double(t) * om_t[static_cast<std::size_t>(i)];
      tab_t[std::size_t(t) * p_t + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
    }
  }
  std::vector<float2> tab_h(static_cast<std::size_t>(hp) * p_h);
  for (int h = 0; h < hp; ++h) {
    for (int i = 0; i < p_h; ++i) {
      const double a = double(h) * om_h[static_cast<std::size_t>(i)];
      tab_h[std::size_t(h) * p_h + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
    }
  }
  std::vector<float2> tab_w(static_cast<std::size_t>(wp) * p_w);
  for (int w = 0; w < wp; ++w) {
    for (int i = 0; i < p_w; ++i) {
      const double a = double(w) * om_w[static_cast<std::size_t>(i)];
      tab_w[std::size_t(w) * p_w + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
    }
  }

  for (int t = 0; t < frames; ++t) {
    const float2* rt = tab_t.data() + std::size_t(t) * p_t;
    for (int h = 0; h < hp; ++h) {
      const float2* rh = tab_h.data() + std::size_t(h) * p_h;
      for (int w = 0; w < wp; ++w) {
        const float2* rw = tab_w.data() + std::size_t(w) * p_w;
        float2* dst = out.data() + ((std::size_t(t) * hp + h) * wp + w) * total_pairs;
        std::copy_n(rt, p_t, dst);
        std::copy_n(rh, p_h, dst + p_t);
        std::copy_n(rw, p_w, dst + p_t + p_h);
      }
    }
  }
  return out;
}

std::vector<float2> build_flash_rope_3d(int t_val, int h_lat, int w_lat) {
  TELA_CHECK(h_lat > 0 && w_lat > 0, "build_flash_rope_3d: non-positive dims");
  const auto om_t = axis_omegas(k_flash_rope_axes[0], k_rope_theta);
  const auto om_h = axis_omegas(k_flash_rope_axes[1], k_rope_theta);
  const auto om_w = axis_omegas(k_flash_rope_axes[2], k_rope_theta);
  const int p_t = int(om_t.size());
  const int p_h = int(om_h.size());
  const int p_w = int(om_w.size());
  const int total_pairs = p_t + p_h + p_w;

  std::vector<float2> row_t(static_cast<std::size_t>(p_t));
  for (int i = 0; i < p_t; ++i) {
    const double a = double(t_val) * om_t[static_cast<std::size_t>(i)];
    row_t[static_cast<std::size_t>(i)] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
  }
  std::vector<float2> tab_h(static_cast<std::size_t>(h_lat) * p_h);
  for (int h = 0; h < h_lat; ++h) {
    for (int i = 0; i < p_h; ++i) {
      const double a = double(h) * om_h[static_cast<std::size_t>(i)];
      tab_h[std::size_t(h) * p_h + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
    }
  }
  std::vector<float2> tab_w(static_cast<std::size_t>(w_lat) * p_w);
  for (int w = 0; w < w_lat; ++w) {
    for (int i = 0; i < p_w; ++i) {
      const double a = double(w) * om_w[static_cast<std::size_t>(i)];
      tab_w[std::size_t(w) * p_w + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
    }
  }

  std::vector<float2> out(std::size_t(h_lat) * w_lat * static_cast<std::size_t>(total_pairs));
  for (int h = 0; h < h_lat; ++h) {
    const float2* rh = tab_h.data() + std::size_t(h) * p_h;
    for (int w = 0; w < w_lat; ++w) {
      const float2* rw = tab_w.data() + std::size_t(w) * p_w;
      float2* dst = out.data() + (std::size_t(h) * w_lat + w) * total_pairs;
      std::copy_n(row_t.data(), p_t, dst);
      std::copy_n(rh, p_h, dst + p_t);
      std::copy_n(rw, p_w, dst + p_t + p_h);
    }
  }
  return out;
}

void transpose_conv2d_oihw_to_ohwi(const __nv_bfloat16* src, __nv_bfloat16* dst, int c_out, int c_in, int kh, int kw) {
  for (int co = 0; co < c_out; ++co) {
    for (int ci = 0; ci < c_in; ++ci) {
      for (int y = 0; y < kh; ++y) {
        for (int x = 0; x < kw; ++x) {
          const std::size_t s = ((std::size_t(co) * c_in + ci) * kh + y) * kw + x;
          const std::size_t d = ((std::size_t(co) * kh + y) * kw + x) * c_in + ci;
          dst[d] = src[s];
        }
      }
    }
  }
}

}
