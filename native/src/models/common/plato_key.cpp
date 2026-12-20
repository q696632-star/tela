#include "models/common/plato_key.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tela {
namespace {

constexpr int k_chunk_rows = 2048;
constexpr std::size_t k_cublas_workspace_bytes = std::size_t(4) << 20;

void check_finite(std::span<const float> values, const std::filesystem::path& path, std::string_view name) {
  for (float v : values) {
    if (!std::isfinite(v))
      throw std::runtime_error(path.string() + ": PlatoKey tensor '" + std::string(name) + "' contains non-finite value");
  }
}

float read_optional_scalar(const Safetensors& st, std::string_view name, float fallback) {
  if (!st.has(name)) return fallback;
  const TensorView& tv = st.at(name);
  if (!is_float_dtype(tv.dtype))
    throw std::runtime_error(st.path().string() + ": PlatoKey scalar '" + std::string(name) + "' must be floating-point");
  std::size_t count = 1;
  for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
  if (count != 1)
    throw std::runtime_error(st.path().string() + ": PlatoKey scalar '" + std::string(name) + "' must have 1 element");
  float value = fallback;
  read_into(st, name, &value, 1);
  if (!std::isfinite(value))
    throw std::runtime_error(st.path().string() + ": PlatoKey scalar '" + std::string(name) + "' is non-finite");
  return value;
}

float parse_contrast_metadata(const Safetensors& st) {
  const auto& meta = st.metadata();
  for (const char* key : {"plato.contrast", "contrast"}) {
    const auto it = meta.find(key);
    if (it == meta.end() || it->second.empty()) continue;
    float value = 1.0f;
    const char* begin = it->second.data();
    const char* end = begin + it->second.size();
    const auto [stop, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || stop != end || !std::isfinite(value) || value <= 0.0f) {
      throw std::runtime_error(st.path().string() + ": invalid PlatoKey metadata '" + key + "=" + it->second + "'");
    }
    return value;
  }
  return 1.0f;
}

PlatoAffine load_affine_pair(const Safetensors& st, std::string_view w_name, std::string_view mx_name,
                             std::string_view my_name, bool transpose_weight, float weight_scale, int& d_source,
                             int& d_target) {
  const TensorView& w_view = st.at(w_name);
  const TensorView& mx_view = st.at(mx_name);
  const TensorView& my_view = st.at(my_name);
  if (!is_float_dtype(w_view.dtype) || !is_float_dtype(mx_view.dtype) || !is_float_dtype(my_view.dtype)) {
    throw std::runtime_error(st.path().string() + ": PlatoKey tensors '" + std::string(w_name) + "', '" +
                             std::string(mx_name) + "', '" + std::string(my_name) + "' must be floating-point");
  }
  if (w_view.shape.size() != 2 || w_view.shape[0] <= 0 || w_view.shape[1] <= 0) {
    throw std::runtime_error(st.path().string() + ": PlatoKey '" + std::string(w_name) + "' must be 2D, got " +
                             format_shape(w_view.shape));
  }
  const int rows = static_cast<int>(w_view.shape[0]);
  const int cols = static_cast<int>(w_view.shape[1]);
  const int src = transpose_weight ? rows : cols;
  const int dst = transpose_weight ? cols : rows;
  if (mx_view.shape.size() != 1 || mx_view.shape[0] != src) {
    throw std::runtime_error(st.path().string() + ": PlatoKey '" + std::string(mx_name) + "' shape " +
                             format_shape(mx_view.shape) + " != [" + std::to_string(src) + "]");
  }
  if (my_view.shape.size() != 1 || my_view.shape[0] != dst) {
    throw std::runtime_error(st.path().string() + ": PlatoKey '" + std::string(my_name) + "' shape " +
                             format_shape(my_view.shape) + " != [" + std::to_string(dst) + "]");
  }
  if (d_source > 0 && src != d_source) {
    throw std::runtime_error(st.path().string() + ": PlatoKey '" + std::string(w_name) + "' source dim " +
                             std::to_string(src) + " != " + std::to_string(d_source));
  }
  if (d_target > 0 && dst != d_target) {
    throw std::runtime_error(st.path().string() + ": PlatoKey '" + std::string(w_name) + "' target dim " +
                             std::to_string(dst) + " != " + std::to_string(d_target));
  }
  d_source = src;
  d_target = dst;

  PlatoAffine out;
  std::vector<float> raw = read_as<float>(st, w_name);
  out.mu_x = read_as<float>(st, mx_name);
  out.mu_y = read_as<float>(st, my_name);
  check_finite(raw, st.path(), w_name);
  check_finite(out.mu_x, st.path(), mx_name);
  check_finite(out.mu_y, st.path(), my_name);

  if (transpose_weight) {
    out.weight.resize(std::size_t(dst) * std::size_t(src));
    for (int s = 0; s < src; ++s) {
      for (int t = 0; t < dst; ++t) {
        out.weight[std::size_t(t) * std::size_t(src) + std::size_t(s)] =
            raw[std::size_t(s) * std::size_t(dst) + std::size_t(t)] * weight_scale;
      }
    }
  } else {
    if (weight_scale != 1.0f) {
      for (float& v : raw) v *= weight_scale;
    }
    out.weight = std::move(raw);
  }
  return out;
}

void load_optional_vision(const Safetensors& st, int d_source, int d_target, PlatoAffine& dst) {
  const bool has_std = st.has("weight_vision") || st.has("mu_x_vision") || st.has("mu_y_vision");
  const bool has_h3 = st.has("vision_R") || st.has("vision_donor_mean") || st.has("vision_target_mean");
  if (!has_std && !has_h3) return;
  if (has_std) {
    if (!st.has("weight_vision") || !st.has("mu_x_vision") || !st.has("mu_y_vision")) {
      throw std::runtime_error(st.path().string() +
                               ": incomplete PlatoKey vision tensors (need weight_vision, mu_x_vision, mu_y_vision)");
    }
    dst = load_affine_pair(st, "weight_vision", "mu_x_vision", "mu_y_vision", false, 1.0f, d_source, d_target);
    return;
  }
  if (!st.has("vision_R") || !st.has("vision_donor_mean") || !st.has("vision_target_mean")) {
    throw std::runtime_error(st.path().string() +
                             ": incomplete PlatoKey vision tensors (need vision_R, vision_donor_mean, vision_target_mean)");
  }
  const float vis_scale = read_optional_scalar(st, "vision_scale", 1.0f);
  dst = load_affine_pair(st, "vision_R", "vision_donor_mean", "vision_target_mean", true, vis_scale, d_source, d_target);
}

std::vector<__nv_bfloat16> load_optional_sink(const Safetensors& st, int d_target) {
  if (!st.has("token0_sink")) return {};
  const TensorView& tv = st.at("token0_sink");
  if (!is_float_dtype(tv.dtype))
    throw std::runtime_error(st.path().string() + ": PlatoKey 'token0_sink' must be floating-point");
  const bool valid_1d = tv.shape.size() == 1 && tv.shape[0] == d_target;
  const bool valid_2d = tv.shape.size() == 2 && tv.shape[0] == 1 && tv.shape[1] == d_target;
  if (!valid_1d && !valid_2d) {
    throw std::runtime_error(st.path().string() + ": PlatoKey 'token0_sink' shape " + format_shape(tv.shape) +
                             " != [" + std::to_string(d_target) + "]");
  }
  const std::vector<float> vals = read_as<float>(st, "token0_sink");
  check_finite(vals, st.path(), "token0_sink");
  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(d_target));
  for (int i = 0; i < d_target; ++i) out[std::size_t(i)] = __float2bfloat16_rn(vals[std::size_t(i)]);
  return out;
}

}

PlatoKey::~PlatoKey() noexcept { release_gpu(); }

PlatoKey::PlatoKey(PlatoKey&& other) noexcept
    : d_source_(std::exchange(other.d_source_, 0)),
      d_target_(std::exchange(other.d_target_, 0)),
      contrast_(std::exchange(other.contrast_, 1.0f)),
      text_(std::move(other.text_)),
      vision_(std::move(other.vision_)),
      token0_sink_(std::move(other.token0_sink_)),
      device_(std::exchange(other.device_, -1)),
      weight_arena_(std::move(other.weight_arena_)),
      work_arena_(std::move(other.work_arena_)),
      d_text_weight_(std::exchange(other.d_text_weight_, nullptr)),
      d_vision_weight_(std::exchange(other.d_vision_weight_, nullptr)) {}

PlatoKey& PlatoKey::operator=(PlatoKey&& other) noexcept {
  if (this != &other) {
    release_gpu();
    d_source_ = std::exchange(other.d_source_, 0);
    d_target_ = std::exchange(other.d_target_, 0);
    contrast_ = std::exchange(other.contrast_, 1.0f);
    text_ = std::move(other.text_);
    vision_ = std::move(other.vision_);
    token0_sink_ = std::move(other.token0_sink_);
    device_ = std::exchange(other.device_, -1);
    weight_arena_ = std::move(other.weight_arena_);
    work_arena_ = std::move(other.work_arena_);
    d_text_weight_ = std::exchange(other.d_text_weight_, nullptr);
    d_vision_weight_ = std::exchange(other.d_vision_weight_, nullptr);
  }
  return *this;
}

PlatoKey PlatoKey::load(const std::filesystem::path& path, int expected_source_hidden, int expected_target_hidden) {
  const Safetensors st(path);
  PlatoKey key;
  key.contrast_ = parse_contrast_metadata(st);

  if (st.has("weight") && st.has("mu_x") && st.has("mu_y")) {
    key.text_ = load_affine_pair(st, "weight", "mu_x", "mu_y", false, 1.0f, key.d_source_, key.d_target_);
  } else if (st.has("R") && st.has("donor_mean") && st.has("target_mean")) {
    const float scale = read_optional_scalar(st, "scale", 1.0f);
    key.text_ = load_affine_pair(st, "R", "donor_mean", "target_mean", true, scale, key.d_source_, key.d_target_);
  } else {
    throw std::runtime_error(path.string() +
                             ": unsupported PlatoKey schema (expected weight/mu_x/mu_y or R/donor_mean/target_mean)");
  }

  if (expected_source_hidden > 0 && key.d_source_ != expected_source_hidden) {
    throw std::runtime_error(path.string() + ": PlatoKey source hidden dim " + std::to_string(key.d_source_) +
                             " != encoder hidden dim " + std::to_string(expected_source_hidden));
  }
  if (expected_target_hidden > 0 && key.d_target_ != expected_target_hidden) {
    throw std::runtime_error(path.string() + ": PlatoKey target hidden dim " + std::to_string(key.d_target_) +
                             " != expected target hidden dim " + std::to_string(expected_target_hidden));
  }

  load_optional_vision(st, key.d_source_, key.d_target_, key.vision_);
  key.token0_sink_ = load_optional_sink(st, key.d_target_);
  return key;
}

void PlatoKey::release_gpu() const noexcept {
  if (device_ >= 0 && (weight_arena_.capacity() > 0 || work_arena_.capacity() > 0)) {
    int prev = -1;
    const bool switched =
        (cudaGetDevice(&prev) == cudaSuccess && prev != device_ && cudaSetDevice(device_) == cudaSuccess);
    work_arena_.release();
    weight_arena_.release();
    if (switched) (void)cudaSetDevice(prev);
  } else {
    work_arena_.release();
    weight_arena_.release();
  }
  d_text_weight_ = nullptr;
  d_vision_weight_ = nullptr;
  device_ = -1;
}

void PlatoKey::ensure_gpu_weights(int device, cudaStream_t stream) const {
  if (device_ >= 0 && device_ != device) release_gpu();
  if (d_text_weight_ != nullptr) return;

  Bump measure = Bump::measure();
  measure.alloc<float>(text_.weight.size());
  if (!vision_.weight.empty()) measure.alloc<float>(vision_.weight.size());

  weight_arena_.resize(measure.bytes());
  Bump bump = Bump::over(weight_arena_.at(0), weight_arena_.capacity());
  float* d_tw = bump.alloc<float>(text_.weight.size());
  CUDA_CHECK(cudaMemcpyAsync(d_tw, text_.weight.data(), text_.weight.size() * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  float* d_vw = nullptr;
  if (!vision_.weight.empty()) {
    d_vw = bump.alloc<float>(vision_.weight.size());
    CUDA_CHECK(cudaMemcpyAsync(d_vw, vision_.weight.data(), vision_.weight.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream));
  }
  d_text_weight_ = d_tw;
  d_vision_weight_ = d_vw;
  device_ = device;
}

void PlatoKey::project_rows(const PlatoAffine& affine, const float* d_weight, std::span<const __nv_bfloat16> states,
                            std::span<const int> row_indices, __nv_bfloat16* out, cudaStream_t stream) const {
  if (row_indices.empty()) return;
  const int max_m = std::min(static_cast<int>(row_indices.size()), k_chunk_rows);
  Bump measure = Bump::measure();
  measure.alloc<float>(std::size_t(max_m) * std::size_t(d_source_));
  measure.alloc<float>(std::size_t(max_m) * std::size_t(d_target_));
  measure.alloc<std::byte>(k_cublas_workspace_bytes);
  if (work_arena_.capacity() < measure.bytes()) work_arena_.resize(measure.bytes());

  Bump bump = Bump::over(work_arena_.at(0), work_arena_.capacity());
  float* d_x = bump.alloc<float>(std::size_t(max_m) * std::size_t(d_source_));
  float* d_y = bump.alloc<float>(std::size_t(max_m) * std::size_t(d_target_));
  void* d_ws = bump.alloc<std::byte>(k_cublas_workspace_bytes);

  std::vector<float> x_host(std::size_t(max_m) * std::size_t(d_source_));
  std::vector<float> y_host(std::size_t(max_m) * std::size_t(d_target_));

  for (std::size_t begin = 0; begin < row_indices.size(); begin += std::size_t(k_chunk_rows)) {
    const int m = static_cast<int>(std::min(std::size_t(k_chunk_rows), row_indices.size() - begin));
    for (int i = 0; i < m; ++i) {
      const std::size_t r = static_cast<std::size_t>(row_indices[begin + std::size_t(i)]);
      const __nv_bfloat16* src_row = states.data() + r * std::size_t(d_source_);
      float* dst_row = x_host.data() + std::size_t(i) * std::size_t(d_source_);
      for (int k = 0; k < d_source_; ++k) {
        dst_row[k] = __bfloat162float(src_row[k]) - affine.mu_x[std::size_t(k)];
      }
    }
    {
      gpu::StreamSyncGuard sync_guard{stream};
      CUDA_CHECK(cudaMemcpyAsync(d_x, x_host.data(), std::size_t(m) * std::size_t(d_source_) * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
      linear::dense_gemm({.w = d_weight,
                          .x = d_x,
                          .y = d_y,
                          .m = m,
                          .n = d_target_,
                          .k = d_source_,
                          .ab_type = CUDA_R_32F,
                          .cd_type = CUDA_R_32F,
                          .compute = CUBLAS_COMPUTE_32F,
                          .alpha = contrast_,
                          .beta = 0.0f,
                          .workspace = d_ws,
                          .workspace_bytes = k_cublas_workspace_bytes},
                         stream);
      CUDA_CHECK(cudaMemcpyAsync(y_host.data(), d_y, std::size_t(m) * std::size_t(d_target_) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      sync_guard.dismiss();
    }

    for (int i = 0; i < m; ++i) {
      const std::size_t r = static_cast<std::size_t>(row_indices[begin + std::size_t(i)]);
      const float* src_row = y_host.data() + std::size_t(i) * std::size_t(d_target_);
      __nv_bfloat16* dst_row = out + r * std::size_t(d_target_);
      for (int j = 0; j < d_target_; ++j) {
        dst_row[j] = __float2bfloat16_rn(src_row[j] + affine.mu_y[std::size_t(j)]);
      }
    }
  }
}

std::vector<__nv_bfloat16> PlatoKey::project(std::span<const __nv_bfloat16> states, std::span<const std::uint8_t> tags,
                                             cudaStream_t stream, bool apply_token0_sink) const {
  if (empty()) throw std::runtime_error("PlatoKey::project: key is not loaded");
  if (states.empty()) return {};
  if ((states.size() % std::size_t(d_source_)) != 0) {
    throw std::invalid_argument("PlatoKey::project: states length " + std::to_string(states.size()) +
                                " is not divisible by source hidden dim " + std::to_string(d_source_));
  }
  const int rows = static_cast<int>(states.size() / std::size_t(d_source_));
  if (!tags.empty() && tags.size() != std::size_t(rows)) {
    throw std::invalid_argument("PlatoKey::project: tags size " + std::to_string(tags.size()) + " != rows " +
                                std::to_string(rows));
  }

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  gpu::DeviceGuard guard(dev);
  ensure_gpu_weights(dev, stream);

  std::vector<__nv_bfloat16> out(std::size_t(rows) * std::size_t(d_target_));
  if (has_vision() && !tags.empty()) {
    std::vector<int> text_rows;
    std::vector<int> vision_rows;
    text_rows.reserve(std::size_t(rows));
    for (int r = 0; r < rows; ++r) {
      if (tags[std::size_t(r)] == 0) vision_rows.push_back(r);
      else text_rows.push_back(r);
    }
    project_rows(text_, d_text_weight_, states, text_rows, out.data(), stream);
    project_rows(vision_, d_vision_weight_, states, vision_rows, out.data(), stream);
  } else {
    std::vector<int> all_rows(static_cast<std::size_t>(rows));
    std::iota(all_rows.begin(), all_rows.end(), 0);
    project_rows(text_, d_text_weight_, states, all_rows, out.data(), stream);
  }

  if (apply_token0_sink && has_token0_sink() && rows > 0) {
    std::memcpy(out.data(), token0_sink_.data(), std::size_t(d_target_) * sizeof(__nv_bfloat16));
  }
  return out;
}

}
