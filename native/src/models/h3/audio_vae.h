#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "models/common/resample.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::audio_vae {

constexpr int k_sample_rate = 32000;
constexpr int k_step_samples = 800;
constexpr int k_streams = 2;
constexpr int k_channels = 32;

struct Wave {
  int count = 0;
  std::vector<float> samples;
};

inline Wave resample(const float* pcm, int count, int channel_count, int rate) {
  if (channel_count < 1 || channel_count > 2)
    throw std::invalid_argument("resample: the sound needs one or two channels");
  media::ResampledAudio r = media::resample_polyphase(pcm, count, channel_count, rate, k_streams, k_sample_rate);
  return {r.count, std::move(r.samples)};
}

struct Crop {
  int first_sample = 0, steps = 0;
};

inline Crop reference_crop(int count) { return {(count % k_step_samples) / 2, count / k_step_samples}; }

enum class Math : std::uint8_t { fp32, tf32 };

using Offset = std::size_t;
struct Layer {
  Offset weight = 0, bias = 0;
  int out = 0, in = 0, taps = 0;
};
struct Norm {
  Offset gamma = 0, beta = 0;
};
struct Unit {
  Offset alpha_a = 0, alpha_b = 0;
  Layer wide, narrow;
  int dilation = 0;
};
struct Block {
  Unit units[3];
  Offset alpha = 0;
  Layer down;
  int stride = 0;
};
struct Layout {
  Layer stem;
  Block blocks[5];
  Offset alpha = 0;
  Layer last;
  Norm norm1, norm2, norm3, norm_mlp;
  Layer qkv;
  Layer attn_proj, proj;
  Layer gate_up, down;
  Layer mean_proj;
  Offset latents_mean = 0, latents_std = 0;
  std::size_t weight_bytes = 0;
  Math math = Math::fp32;
};

struct Model : Layout {
  static std::unique_ptr<Model> load(const std::filesystem::path& checkpoint, Math math = Math::fp32);
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const float* device_data() const { return reinterpret_cast<const float*>(device_arena_.at(0)); }

 private:
  explicit Model(const std::filesystem::path& checkpoint, Math math);
  Arena device_arena_;
};

struct HostModel : Layout {
  std::unique_ptr<Pinned> pinned;

  static std::unique_ptr<HostModel> load(const std::filesystem::path& checkpoint, Math math = Math::fp32);
  HostModel(const HostModel&) = delete;
  HostModel& operator=(const HostModel&) = delete;

 private:
  explicit HostModel(const std::filesystem::path& checkpoint, Math math);
};

struct AntiAliasAct {
  Offset alpha = 0;
  Offset inv_beta = 0;
  Offset up_filter = 0;
  Offset down_filter = 0;
};
struct AmpBlock {
  AntiAliasAct acts[6];
  Layer convs1[3];
  Layer convs2[3];
  int kernel = 0;
};
struct UpStage {
  Layer up;
  int stride = 0;
  AmpBlock resblocks[3];
};
struct DecoderLayout {
  Layer dec_in_proj;
  Layer conv_pre;
  UpStage stages[7];
  AntiAliasAct act_post;
  Offset conv_post_weight = 0;
  Offset latents_mean = 0, latents_std = 0;
  std::size_t weight_bytes = 0;
  Math math = Math::fp32;
};

struct DecoderHostModel : DecoderLayout {
  std::unique_ptr<Pinned> pinned;
  mutable PinnedUploader uploader;

  static std::unique_ptr<DecoderHostModel> load(const std::filesystem::path& checkpoint, Math math = Math::fp32,
                                                int threads = 0, const std::atomic<bool>* cancel = nullptr);
  DecoderHostModel(const DecoderHostModel&) = delete;
  DecoderHostModel& operator=(const DecoderHostModel&) = delete;

 private:
  explicit DecoderHostModel(int threads) : uploader("audio_vae_upload", std::size_t(32) << 20, threads) {}
};

DecoderLayout measure_decoder_layout(Math math = Math::fp32) noexcept;
std::size_t decode_weight_bytes() noexcept;
std::size_t scratch_bytes(int steps);
std::size_t scratch_bytes(const HostModel& model, int steps);
std::size_t decode_scratch_bytes(int steps);
std::size_t decode_scratch_bytes(const DecoderHostModel& model, int steps);

struct Stage {
  std::string name;
  int rows = 0, cols = 0;
  std::vector<float> values;
};

std::vector<float> encode(const Model& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages = nullptr);

std::vector<float> encode(const HostModel& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages = nullptr);

std::vector<std::vector<float>> encode(const HostModel& model, const Wave& wave, const std::vector<Crop>& crops,
                                       void* scratch, cudaStream_t stream);

std::vector<float> decode(const DecoderHostModel& model, const float* latent, int steps, void* scratch,
                          cudaStream_t stream);

}
