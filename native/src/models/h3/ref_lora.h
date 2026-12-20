#pragma once

#include "core/cuda_raii.h"
#include "core/ring.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace tela::model {

struct RefDims {
  int blocks = 0;
  int hidden = 0;
  int ffn = 0;
  int heads = 0;
  int head_dim = 0;
  std::string_view ref_block_prefix = "transformer_blocks.";

  int inner_dim() const noexcept { return heads * head_dim; }
  int qkv_dim() const noexcept { return 3 * inner_dim(); }
};

struct RefBlock {
  lora::Factors q{}, k{}, v{}, out{}, fc1{}, fc2{};

  static bool active(const lora::Factors& f) noexcept { return f.lora.a != nullptr && f.lora.rank > 0; }
  bool has_qkv() const noexcept { return active(q) || active(k) || active(v); }
};

class RefLora {
 public:
  static std::unique_ptr<RefLora> open(const std::filesystem::path& file, const RefDims& dims, float strength = 1.f);
  ~RefLora();
  RefLora(const RefLora&) = delete;
  RefLora& operator=(const RefLora&) = delete;

  std::size_t scratch_bytes(int ref_rows) const;
  bool has_block(int block) const noexcept { return block >= 0 && block < dims_.blocks && blocks_[block].bytes > 0; }
  bool has_fc1(int block) const noexcept {
    return block >= 0 && block < dims_.blocks && blocks_[block].slots[4].lora.rank > 0;
  }
  bool has_fc2(int block) const noexcept {
    return block >= 0 && block < dims_.blocks && blocks_[block].slots[5].lora.rank > 0;
  }
  std::size_t host_bytes() const noexcept { return pinned_ ? pinned_->size() : 0; }

  RefBlock acquire(int block, void* scratch, cudaStream_t compute);
  void release(int block, cudaStream_t compute);
  void sync() const;

  void add_qkv(const RefBlock& blk, const linear::Norm& norm1, const __nv_bfloat16* h, int ref_begin, int ref_end,
               __nv_bfloat16* qkv, void* scratch, cudaStream_t stream, int qkv_row_offset = 0) const;
  void add_out(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
               __nv_bfloat16* y, void* scratch, cudaStream_t stream) const;
  void add_out_gate(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                    const linear::Gate& gate, void* scratch, cudaStream_t stream) const;
  void add_fc1(const RefBlock& blk, const linear::Norm& norm2, const __nv_bfloat16* h, int chunk_begin, int chunk_rows,
               int ref_begin, int ref_end, __nv_bfloat16* fc1_chunk, void* scratch, cudaStream_t stream) const;
  void add_fc2(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
               int ref_begin, int ref_end, __nv_bfloat16* y_chunk, void* scratch, cudaStream_t stream,
               linear::Input input = linear::Input::swiglu) const;
  void add_fc2_gate(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                    int ref_begin, int ref_end, const linear::Gate& gate, void* scratch, cudaStream_t stream,
                    linear::Input input = linear::Input::swiglu) const;

 private:
  RefLora() = default;
  void ensure_stream();
  void issue_copies();
  std::size_t max_branch_ws_bytes(int strip_rows) const;

  struct BlockMeta {
    std::size_t host_off = 0, bytes = 0;
    std::array<lora::Factors, 6> slots{};
  };

  RefDims dims_{};
  std::unique_ptr<Pinned> pinned_;
  std::vector<BlockMeta> blocks_;
  std::vector<int> piece_index_;
  std::vector<int> active_blocks_;
  std::size_t slot_bytes_ = 0, slot_stride_ = 0;

  cudaStream_t compute_ = nullptr;
  gpu::Event start_ev_;
  std::array<gpu::Event, 2> copied_{}, freed_{};
  gpu::Stream copy_stream_;
  std::byte* ring_base_ = nullptr;
  int ring_start_ = 0;
  mutable int ring_next_ = -1, issued_ = 0, released_ = 0;
};

}
