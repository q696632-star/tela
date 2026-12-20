#include "models/common/horizon_basis.h"

#include "core/check.h"
#include "core/math.h"
#include "core/parse.h"
#include "kernels/linear/blas.h"
#include "lora/lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::basis {
namespace {

constexpr int k_coeff_tile = 256, k_threads = 256;
constexpr std::size_t k_align = 256, k_gemm_ws_bytes = std::size_t(4) << 20;

struct CoeffTile {
  float c[k_coeff_tile];
  int count;
};

__global__ void blend_basis_kernel(const __nv_bfloat16* __restrict__ b, std::size_t elems, CoeffTile tile,
                                   float* __restrict__ accum, __nv_bfloat16* __restrict__ out, bool is_first,
                                   bool is_last) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  float acc = is_first ? 0.f : accum[i];
  for (int k = 0; k < tile.count; ++k)
    acc = fmaf(tile.c[k], __bfloat162float(b[std::size_t(k) * elems + i]), acc);
  if (is_last) out[i] = __float2bfloat16_rn(acc);
  else accum[i] = acc;
}

void req_arg(bool ok, const char* msg) {
  if (!ok) throw std::invalid_argument(std::string("horizon_basis: ") + msg);
}

double raw_time(double s, double shift) noexcept { return s / (shift - (shift - 1.0) * s); }

double segment_integral(double l, double r, double slope, double vl, double shift, double k) noexcept {
  const double len = r - l;
  if (!(len > 0.0)) return 0.0;
  const double zl = 1.0 + k * (1.0 - l), zr = zl - k * len;
  const double mass = (shift * len) / (zl * zr), beta = (k * len) / zl;
  const double f = std::abs(beta) < 1e-3
                       ? 0.5 + beta * (1.0 / 6.0 + beta * (1.0 / 12.0 + beta * (1.0 / 20.0)))
                       : (beta + (1.0 - beta) * std::log(1.0 - beta)) / (beta * beta);
  return mass * (vl + slope * len * f);
}

struct ScratchLayout { std::size_t b_eff = 0, accum = 0, total = 0; };

ScratchLayout scratch_layout(int out_dim, int rank, int basis_count) noexcept {
  if (out_dim <= 0 || rank <= 0 || basis_count <= 0) return {};
  const std::size_t elems = std::size_t(out_dim) * std::size_t(rank);
  const std::size_t b_eff = round_up(elems * sizeof(__nv_bfloat16), k_align);
  const std::size_t accum = basis_count > k_coeff_tile ? round_up(elems * sizeof(float), k_align) : 0;
  return {b_eff, accum, b_eff + accum + k_gemm_ws_bytes};
}

struct StreamTensors {
  std::string stem, adapter_name, a_name, b_name;
  const TensorView *a = nullptr, *b = nullptr;
};

bool matches_any_spec(std::string_view raw_stem, std::span<const StreamSpec> specs) noexcept {
  const std::string_view bare = lora::strip_prefixes(raw_stem);
  return std::any_of(specs.begin(), specs.end(), [&](const StreamSpec& sp) { return bare == sp.stem; });
}

std::optional<StreamTensors> find_stream(const Safetensors& st, std::string_view canonical_stem) {
  std::optional<StreamTensors> found;
  for (const std::string& name : st.names()) {
    const auto pk = lora::parse_adapter_key(name);
    if (!pk || (pk->role != lora::KeyRole::lora_down && pk->role != lora::KeyRole::lora_up)) continue;
    if (lora::strip_prefixes(pk->stem) != canonical_stem) continue;
    if (!found) found = StreamTensors{std::string(pk->stem), std::string(pk->adapter_name), {}, {}, nullptr, nullptr};
    if (pk->role == lora::KeyRole::lora_down && !found->a) {
      found->a_name = name;
      found->a = &st.at(name);
      if (!pk->adapter_name.empty()) found->adapter_name = std::string(pk->adapter_name);
    } else if (pk->role == lora::KeyRole::lora_up && !found->b) {
      found->b_name = name;
      found->b = &st.at(name);
      if (!pk->adapter_name.empty()) found->adapter_name = std::string(pk->adapter_name);
    }
  }
  return (found && found->a) ? found : std::nullopt;
}

template <class Fn>
void for_each_stream(const Safetensors& st, std::span<const StreamSpec> specs, Fn&& fn) {
  for (std::size_t i = 0; i < specs.size(); ++i)
    if (const auto f = find_stream(st, specs[i].stem); f && f->b) fn(i, specs[i], *f);
}

std::optional<std::string_view> find_meta(const Safetensors& st, std::string_view k1, std::string_view k2 = "") {
  for (std::string_view key : {k1, k2})
    if (!key.empty())
      if (const auto it = st.metadata().find(std::string(key)); it != st.metadata().end() && !it->second.empty())
        return it->second;
  return std::nullopt;
}

}

float coeffs(Kind kind, float sigma, float sigma_next, float shift_from, std::span<float> out, float shift_to) {
  req_arg(kind == Kind::triangular, "unsupported basis kind");
  req_arg(!out.empty(), "basis_count must be positive");
  req_arg(std::isfinite(shift_from) && shift_from > 0.f, "invalid shift");
  req_arg(shift_to == 0.f || (std::isfinite(shift_to) && shift_to > 0.f), "invalid shift_to");
  req_arg(std::isfinite(sigma) && std::isfinite(sigma_next) && sigma >= -1e-5f && sigma <= 1.f + 1e-5f &&
              sigma_next >= -1e-5f && sigma_next <= 1.f + 1e-5f && sigma_next <= sigma + 1e-5f,
          "invalid descending sigma interval");

  const double s_cur = std::clamp(double(sigma), 0.0, 1.0), s_next = std::clamp(double(sigma_next), 0.0, s_cur);
  const double u0 = std::clamp(1.0 - raw_time(s_cur, double(shift_from)), 0.0, 1.0);
  const double u1 = std::clamp(1.0 - raw_time(s_next, double(shift_from)), u0, 1.0);
  const double shift = double(shift_to > 0.f ? shift_to : shift_from);
  const int count = int(out.size());
  if (count == 1) { out[0] = 1.f; return 1.f; }

  const double h = 1.0 / double(count - 1), inv_h = 1.0 / h;
  if (u1 - u0 < 1e-6) {
    for (int i = 0; i < count; ++i)
      out[std::size_t(i)] = float(std::max(0.0, 1.0 - std::abs(u0 - double(i) * h) * inv_h));
  } else {
    const double k = shift - 1.0;
    const double delta = (shift * (u1 - u0)) / ((1.0 + k * (1.0 - u0)) * (1.0 + k * (1.0 - u1)));
    for (int i = 0; i < count; ++i) {
      const double mu = double(i) * h;
      const double lp = std::max(u0, mu - h), rp = std::min(u1, mu);
      const double lm = std::max(u0, mu), rm = std::min(u1, mu + h);
      out[std::size_t(i)] = float((segment_integral(lp, rp, inv_h, 1.0 + (lp - mu) * inv_h, shift, k) +
                                   segment_integral(lm, rm, -inv_h, 1.0 - (lm - mu) * inv_h, shift, k)) /
                                  delta);
    }
  }
  double sum = 0.0;
  for (float v : out) sum += double(v);
  return float(sum);
}

std::size_t scratch_bytes(int out_dim, int rank, int basis_count) noexcept {
  return scratch_layout(out_dim, rank, basis_count).total;
}

void materialize(const __nv_bfloat16* base_w, const Factors& factors, std::span<const float> c, float base_scale,
                 __nv_bfloat16* out_w, void* scratch, std::size_t scratch_cap_bytes, cudaStream_t stream) {
  req_arg(base_w && out_w && factors.a && factors.b, "null weight or factor pointer");
  req_arg(out_w != base_w, "out_w must not alias base_w");
  req_arg(factors.out_dim > 0 && factors.in_dim > 0 && factors.rank > 0 && factors.basis_count > 0,
          "non-positive factor dimensions");
  req_arg(c.size() == std::size_t(factors.basis_count), "coefficient count does not match basis_count");
  req_arg(std::isfinite(factors.scale) && std::isfinite(base_scale), "non-finite scale");
  for (float v : c) req_arg(std::isfinite(v), "non-finite coefficient");

  const std::size_t out_bytes = std::size_t(factors.out_dim) * std::size_t(factors.in_dim) * sizeof(__nv_bfloat16);
  if (factors.scale == 0.f && base_scale == 1.f) {
    CUDA_CHECK(cudaMemcpyAsync(out_w, base_w, out_bytes, cudaMemcpyDeviceToDevice, stream));
    return;
  }

  const ScratchLayout sl = scratch_layout(factors.out_dim, factors.rank, factors.basis_count);
  req_arg(scratch && scratch_cap_bytes >= sl.total, "scratch buffer too small for materialize");

  const std::size_t elems = std::size_t(factors.out_dim) * std::size_t(factors.rank);
  auto* at = static_cast<std::byte*>(scratch);
  auto* b_eff = reinterpret_cast<__nv_bfloat16*>(at);
  auto* accum = sl.accum > 0 ? reinterpret_cast<float*>(at + sl.b_eff) : nullptr;
  const unsigned grid = blocks_for(elems, k_threads);
  for (int off = 0; off < factors.basis_count; off += k_coeff_tile) {
    CoeffTile tile{};
    tile.count = std::min(k_coeff_tile, factors.basis_count - off);
    std::memcpy(tile.c, c.data() + off, std::size_t(tile.count) * sizeof(float));
    blend_basis_kernel<<<grid, k_threads, 0, stream>>>(factors.b + std::size_t(off) * elems, elems, tile, accum, b_eff,
                                                       off == 0, off + tile.count == factors.basis_count);
    CUDA_CHECK(cudaGetLastError());
  }

  CUDA_CHECK(cudaMemcpyAsync(out_w, base_w, out_bytes, cudaMemcpyDeviceToDevice, stream));
  linear::dense_gemm(
      {.w = factors.a, .x = b_eff, .y = out_w, .m = factors.out_dim, .n = factors.in_dim, .k = factors.rank,
       .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F, .alpha = factors.scale,
       .beta = base_scale, .workspace = at + sl.b_eff + sl.accum, .workspace_bytes = k_gemm_ws_bytes,
       .trans_w = false, .trans_x = false},
      stream);
}

Meta parse_meta(const Safetensors& st, const std::filesystem::path& path) {
  Meta out{};
  if (const auto k = find_meta(st, "horizon_basis"); k && *k != "triangular")
    throw std::runtime_error(std::format("{}: unsupported __metadata__.horizon_basis '{}' (expected 'triangular')",
                                         path.string(), *k));
  if (const auto s = find_meta(st, "horizon_final_step_scale", "anyflow2_final_step_size_scale"))
    out.final_step_scale = parse::positive<float>(path.string() + ": __metadata__.horizon_final_step_scale", *s, *s);
  else
    out.final_step_scale = parse::ascii_lower(path.filename().string()).find("ref2va") != std::string::npos ? 0.6f : 0.5f;
  if (const auto s = find_meta(st, "horizon_steps", "anyflow2_steps"))
    out.default_steps = parse::positive<int>(path.string() + ": __metadata__.horizon_steps", *s, *s);
  return out;
}

bool has_any_stream(const Safetensors& st, std::span<const StreamSpec> specs) noexcept {
  for (const std::string& name : st.names()) {
    const auto pk = lora::parse_adapter_key(name);
    if (!pk) continue;
    if (matches_any_spec(pk->stem, specs)) return true;
    if (pk->role == lora::KeyRole::alpha) {
      if (const std::size_t dot = pk->stem.rfind('.'); dot != std::string_view::npos &&
          matches_any_spec(pk->stem.substr(0, dot), specs))
        return true;
    }
  }
  return false;
}

void validate_streams(const Safetensors& st, const std::filesystem::path& path, std::span<const StreamSpec> specs,
                      float strength) {
  if (!std::isfinite(strength)) throw std::runtime_error(path.string() + ": non-finite LoRA strength");
  for (const std::string& name : st.names()) {
    const auto pk = lora::parse_adapter_key(name);
    if (!pk || pk->role == lora::KeyRole::lora_down) continue;
    std::string_view stem = pk->stem;
    if (pk->role == lora::KeyRole::alpha && !matches_any_spec(stem, specs)) {
      if (const std::size_t dot = stem.rfind('.'); dot != std::string_view::npos) stem = stem.substr(0, dot);
    }
    if (!matches_any_spec(stem, specs)) continue;
    if (!find_stream(st, lora::strip_prefixes(stem)).has_value())
      throw std::runtime_error(std::format("{}: orphaned basis_proj tensor '{}' has no matching lora_A/lora_down",
                                           path.string(), name));
  }
  for (const StreamSpec& sp : specs) {
    const auto found = find_stream(st, sp.stem);
    if (!found) {
      if (sp.required)
        throw std::runtime_error(std::format("{}: missing required horizon basis stream {}.lora_{{A,B}}.weight",
                                             path.string(), sp.stem));
      continue;
    }
    if (!found->b)
      throw std::runtime_error(std::format("{}: {} has no matching up weight", path.string(), found->a_name));
    const TensorView &a = *found->a, &b = *found->b;
    const bool ok_dt = (is_float_dtype(a.dtype) || a.dtype == Dtype::f8_e4m3) &&
                       (is_float_dtype(b.dtype) || b.dtype == Dtype::f8_e4m3);
    const bool ok = ok_dt && a.shape.size() == 2 && b.shape.size() == 2 &&
                    a.shape[0] >= 1 && a.shape[1] == sp.in_dim && b.shape[1] == a.shape[0] &&
                    b.shape[0] >= sp.out_dim && (b.shape[0] % sp.out_dim) == 0;
    if (!ok)
      throw std::runtime_error(std::format("{}: {} shape/dtype mismatch (A={}, B={}, need in_dim={}, B rows divisible by {})",
                                           path.string(), sp.stem, format_shape(a.shape), format_shape(b.shape),
                                           sp.in_dim, sp.out_dim));
    (void)lora::resolve_scale(st, path, found->stem, found->adapter_name, int(a.shape[0]), strength);
  }
}

std::size_t factor_bytes(const Safetensors& st, std::span<const StreamSpec> specs) {
  std::size_t total = 0;
  for_each_stream(st, specs, [&](std::size_t, const StreamSpec&, const StreamTensors& f) {
    for (const TensorView* v : {f.a, f.b})
      total += round_up(std::size_t(v->shape[0]) * std::size_t(v->shape[1]) * sizeof(__nv_bfloat16), k_align);
  });
  return total;
}

std::vector<Factors> load_factors(const Safetensors& st, const std::filesystem::path& path,
                                  std::span<const StreamSpec> specs, float strength, void* dev_mem,
                                  cudaStream_t stream, PinnedUploader* uploader) {
  std::vector<Factors> out(specs.size());
  std::vector<DevCopy> batch;
  std::vector<std::vector<__nv_bfloat16>> conv_bufs;
  conv_bufs.reserve(specs.size() * 2);
  bool needs_sync = false;
  auto* at = static_cast<std::byte*>(dev_mem);

  auto upload = [&](const std::string& name, const TensorView& v) -> const __nv_bfloat16* {
    const std::size_t count = std::size_t(v.shape[0]) * std::size_t(v.shape[1]), bytes = count * sizeof(__nv_bfloat16);
    ByteSource src = st.slice(v);
    const void* host_ptr = v.data;
    if (v.dtype != Dtype::bf16) {
      auto& buf = conv_bufs.emplace_back(count);
      read_into(st, name, buf.data(), count);
      host_ptr = buf.data();
      src = {reinterpret_cast<const std::byte*>(host_ptr), bytes, nullptr, 0};
      needs_sync = needs_sync || !uploader;
    }
    if (uploader) batch.push_back({at, src});
    else CUDA_CHECK(cudaMemcpyAsync(at, host_ptr, bytes, cudaMemcpyHostToDevice, stream));
    const auto* dev = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(bytes, k_align);
    return dev;
  };

  for_each_stream(st, specs, [&](std::size_t i, const StreamSpec& sp, const StreamTensors& f) {
    const int rank = int(f.a->shape[0]);
    out[i] = {upload(f.a_name, *f.a), upload(f.b_name, *f.b), int(f.b->shape[0] / sp.out_dim),
              sp.out_dim, sp.in_dim, rank, lora::resolve_scale(st, path, f.stem, f.adapter_name, rank, strength)};
  });
  if (uploader && !batch.empty()) uploader->upload_batch(batch, stream);
  else if (needs_sync) gpu::sync_setup(stream);
  return out;
}

ExportData prepare_export(const Safetensors& st, const std::filesystem::path& path, std::span<const StreamSpec> specs,
                          float strength, std::string_view dst_root) {
  const Meta m = parse_meta(st, path);
  ExportData out;
  out.metadata = {{"horizon_basis", "triangular"},
                  {"horizon_final_step_scale", std::format("{:g}", m.final_step_scale)},
                  {"horizon_steps", std::to_string(m.default_steps)}};
  auto push_bf16 = [&](std::string dst_name, const std::string& src_name, const TensorView& v) {
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= std::size_t(d);
    std::vector<std::byte> buf(count * sizeof(__nv_bfloat16));
    if (v.dtype == Dtype::bf16) std::memcpy(buf.data(), v.data, buf.size());
    else read_into(st, src_name, reinterpret_cast<__nv_bfloat16*>(buf.data()), count);
    out.specs.push_back({std::move(dst_name), "BF16", v.shape, buf.size()});
    out.payloads.push_back(std::move(buf));
  };
  for_each_stream(st, specs, [&](std::size_t, const StreamSpec& sp, const StreamTensors& f) {
    const int rank = int(f.a->shape[0]);
    const float scale = lora::resolve_scale(st, path, f.stem, f.adapter_name, rank, strength);
    const std::string dst_stem = std::string(dst_root) + std::string(sp.stem);
    push_bf16(dst_stem + ".lora_A.weight", f.a_name, *f.a);
    push_bf16(dst_stem + ".lora_B.weight", f.b_name, *f.b);
    if (std::fabs(scale - 1.f) > 1e-6f) {
      const float alpha = float(double(scale) * double(rank));
      std::vector<std::byte> buf(sizeof(float));
      std::memcpy(buf.data(), &alpha, sizeof(float));
      out.specs.push_back({dst_stem + ".alpha", "F32", {}, sizeof(float)});
      out.payloads.push_back(std::move(buf));
    }
  });
  return out;
}

}
