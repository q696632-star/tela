#pragma once

#include "core/heap.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/h3/dit.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace tela::model {

struct ControlHeader {
  int blocks = 0;
  std::vector<int> injection_layers;
  int in_channels = 0;
  bool inpaint_post_norm = false;
};

struct ControlBlock {
  Block base;
  linear::Weight after_proj;
  const float* after_bias = nullptr;
  int inject_layer = 0;
};

struct ControlNet {
  Heap heap;
  std::filesystem::path path;
  linear::Format format = linear::Format::bf16;
  ControlHeader header;
  std::vector<ControlBlock> blocks;
  std::array<int, block_count> block_at_layer{};
  linear::Weight before_proj;
  const float* before_bias = nullptr;
  const __nv_bfloat16* proj_in = nullptr;
  const float* proj_in_bias = nullptr;
};

namespace controlnet {

ControlHeader probe(const Safetensors& file, const std::filesystem::path& path);
std::size_t estimate_bytes(const std::filesystem::path& path, linear::Format format);
bool needs_conversion(const std::filesystem::path& path, linear::Format format);
std::unique_ptr<ControlNet> load(const std::filesystem::path& path, linear::Format format, cudaStream_t stream,
                                 const std::filesystem::path& spill_dir = {});

bool is_on(const Request& request, float sigma) noexcept;
bool receives_skip(layout::Kind kind) noexcept;
std::size_t scratch_bytes(const Model& model, int rows);
std::size_t mapped_bytes(const Model& model) noexcept;
std::size_t used_bytes(const Model& model) noexcept;
std::size_t buffer_bytes(int rows, std::size_t video_floats) noexcept;

void prepare(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);
void begin(Model& model, const Request& request, const layout::Layout& layout, cudaStream_t stream);
void inject(Model& model, const Request& request, int block, const plan::Position& at, const Modulation& mod,
            const layout::Layout& layout, cudaStream_t stream);

}

}
