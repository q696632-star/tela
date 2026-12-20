#pragma once

#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace tela::gpu {

struct Facts {
  int cc = 0;
  int sms = 0;
  std::size_t l2 = 0;
  std::size_t persisting_l2_max = 0;
  std::size_t smem_per_sm = 0;
  std::size_t smem = 0;
  std::size_t vram = 0;
  bool has_fp8 = false;
  bool has_fp4 = false;
  bool is_integrated = false;
};

enum class Support : std::uint8_t {
  tested,
  untested,
  unsupported,
};

enum class Residency : std::uint8_t {
  keep,
  park,
};
inline constexpr std::pair<std::string_view, Residency> residency_names[] = {{"keep", Residency::keep}, {"park", Residency::park}};

// VAE decoder attention backend.
//
// `auto_` picks the FP8 e4m3 kernel when the device has an FP8 tensor core
// (compute capability 8.9 / Ada, 9.0 / Hopper, 10.x / Blackwell) and the
// INT8-quantized kernel otherwise. The INT8 kernel is the only one Volta
// (sm_70 / V100) can run: there the mma is emulated with dp4a, which stays
// numerically exact.
enum class VaePath : std::uint8_t {
  auto_,
  int8,
  fp8,
};
inline constexpr std::pair<std::string_view, VaePath> vae_path_names[] = {{"auto", VaePath::auto_},
                                                                         {"int8", VaePath::int8},
                                                                         {"fp8", VaePath::fp8}};

struct Precision {
  linear::Format weights;
  linear::Path linear;
  attn::Path dense;
  attn::Path sparse;
};
std::string name(const Precision& precision);

struct Overrides {
  std::optional<linear::Format> weights;
  std::optional<linear::Path> linear;
  std::optional<attn::Path> dense, sparse;
  std::optional<VaePath> vae;
  std::optional<Residency> residency;
};

struct Profile {
  Facts facts;
  Support support;
  Precision precision;
  // Resolved VAE decoder attention backend (never `auto_`).
  VaePath vae = VaePath::auto_;
  Residency residency;
};

Facts read(int device);
std::string device_name(int device);
bool has_fp4_device(int device) noexcept;
double dram_peak_gbps(int mem_clock_khz, int bus_bits, bool is_integrated) noexcept;
attn::Device device(const Facts& facts);
Profile pick(const Facts& facts, const Overrides& overrides);

bool supported(linear::Format format, const Facts& facts);
bool supported(linear::Path path, const Facts& facts);
bool supported(linear::Format format, linear::Path path, const Facts& facts);
bool supported(attn::Path path, const Facts& facts);
bool supported(VaePath path, const Facts& facts);

}
