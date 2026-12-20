#pragma once

#include "models/common/fit.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::vae {

enum class EncodePrecision : std::uint8_t {
  fp16,
  int8_levels01,
};

// VAE decoder attention backend.
//
// `auto_` resolves at launch time: the FP8 e4m3 kernel when the device has an
// FP8 tensor core (compute capability 8.9 / Ada, 9.0 / Hopper, 10.x /
// Blackwell), the INT8-quantized kernel otherwise. Volta (sm_70 / V100) has no
// FP8 support at all - there the INT8 kernel runs with the tensor core mma
// emulated in dp4a, which stays numerically exact.
enum class DecAttnBackend : std::uint8_t {
  auto_,
  int8,
  fp8,
};

// Selects the backend for the whole process (set once, at engine setup).
void set_dec_attn_backend(DecAttnBackend backend) noexcept;
DecAttnBackend dec_attn_backend() noexcept;
// Backend that would actually run on this device: "fp8" or "int8".
const char* dec_attn_backend_name();

struct EncodeTap {
  std::string name;
  int c = 0, t = 0, h = 0, w = 0;
  std::vector<__half> values;
};

class Encoder {
 public:
  static std::unique_ptr<Encoder> load(const std::filesystem::path& checkpoint,
                                       EncodePrecision precision = EncodePrecision::fp16);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  static int latent_frames(int frames);
  void set_vram_budget(std::size_t bytes);
  void release_gpu() const noexcept;
  std::size_t weights_bytes(int frames) const;
  std::size_t scratch_bytes(int frames, int height, int width) const;

  std::vector<float> encode(const std::uint8_t* frames, int count, int height, int width,
                            void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                            std::vector<EncodeTap>* taps = nullptr) const;

  std::vector<float> encode(const __half* model_in, int count, int height, int width,
                            void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                            std::vector<EncodeTap>* taps = nullptr) const;

 private:
  struct Impl;
  explicit Encoder(const std::filesystem::path& checkpoint, EncodePrecision precision);
  std::unique_ptr<Impl> impl_;
};

struct DecodeTap {
  std::vector<float> blocks;
  std::vector<float> pixels;
};

enum class DecodePrecision : std::uint8_t {
  int8,
  int8_bf16,
  int4,
  fp16,
};

class Decoder {
 public:
  static std::unique_ptr<Decoder> load(const std::filesystem::path& checkpoint,
                                       DecodePrecision precision = DecodePrecision::int8, int threads = 0,
                                       const std::atomic<bool>* cancel = nullptr,
                                       const std::filesystem::path& spill_dir = {});
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static int output_frames(int latent_t);
  static bool is_float_checkpoint(const Safetensors& st) noexcept;
  static std::size_t host_bytes(DecodePrecision precision = DecodePrecision::int8) noexcept;
  static std::size_t scratch_bytes(int t, int h, int w, DecodePrecision precision, std::size_t vram_budget = 0);

  void set_vram_budget(std::size_t bytes);
  void release_gpu() const noexcept;
  std::size_t scratch_bytes(int t, int h, int w) const;

  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w,
                                   void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;

  DecodeTap decode_tile(const float* post_quant_z, int t, int h, int w,
                        void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit Decoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
