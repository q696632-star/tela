#include "models/h3/ref_lora.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::model {
namespace {

constexpr std::size_t k_align = 256;
constexpr int k_strip_max = 1024;

struct TargetSpec {
  const char* suffix;
  int out_rows, in_cols;
};

std::array<TargetSpec, 6> target_specs(const RefDims& d) noexcept {
  const int inner = d.inner_dim();
  return {{
      {"attn.to_q", inner, d.hidden},
      {"attn.to_k", inner, d.hidden},
      {"attn.to_v", inner, d.hidden},
      {"attn.to_out.0", d.hidden, inner},
      {"ff.net.0.proj", 2 * d.ffn, d.hidden},
      {"ff.net.2", d.hidden, d.ffn},
  }};
}

struct ScratchView {
  std::byte* ring = nullptr;
  __nv_bfloat16* norm_act = nullptr;
  void* branch_ws = nullptr;
};

ScratchView carve_scratch(Bump& b, std::size_t slot_stride, int strip_rows, int hidden, std::size_t branch_ws_bytes) {
  return {
      .ring = b.alloc<std::byte>(2 * slot_stride, k_align),
      .norm_act = b.alloc<__nv_bfloat16>(std::size_t(strip_rows) * std::size_t(hidden), k_align),
      .branch_ws = branch_ws_bytes > 0 ? b.alloc<std::byte>(branch_ws_bytes, k_align) : nullptr,
  };
}

void run_branch_strips(const lora::Factors& f, linear::Input input, const __nv_bfloat16* src, int chunk_begin,
                       int r_lo, int r_hi, int in_cols, int out_cols, __nv_bfloat16* dst, const linear::Gate* gate,
                       void* branch_ws, cudaStream_t stream) {
  if (!RefBlock::active(f) || r_hi <= r_lo) return;
  const std::span<const lora::Factors> fs(&f, 1);
  const std::size_t in_stride = (input == linear::Input::swiglu) ? (2 * std::size_t(in_cols)) : std::size_t(in_cols);
  for (int r0 = r_lo; r0 < r_hi; r0 += k_strip_max) {
    const int m = std::min(k_strip_max, r_hi - r0);
    const int local = r0 - chunk_begin;
    const __nv_bfloat16* in = src + std::size_t(local) * in_stride;
    if (gate) {
      linear::Gate g = *gate;
      g.begin = gate->begin + local;
      lora::branch_gate(fs, input, in, m, in_cols, g, branch_ws, stream, out_cols);
    } else {
      lora::branch(fs, input, in, m, in_cols, dst + std::size_t(local) * std::size_t(out_cols), branch_ws, stream,
                   out_cols);
    }
  }
}

}

std::unique_ptr<RefLora> RefLora::open(const std::filesystem::path& file, const RefDims& dims, float strength) {
  if (dims.blocks <= 0 || dims.hidden <= 0 || dims.ffn <= 0 || dims.heads <= 0 || dims.head_dim <= 0)
    throw std::invalid_argument("RefLora::open: model dimensions must be positive");
  if (dims.ref_block_prefix.empty())
    throw std::invalid_argument("RefLora::open: ref_block_prefix must not be empty");

  const auto targets = target_specs(dims);
  std::vector<lora::Linear> linears;
  linears.reserve(std::size_t(dims.blocks) * 6);
  for (int b = 0; b < dims.blocks; ++b) {
    const std::string pfx = std::string(dims.ref_block_prefix) + std::to_string(b) + ".";
    for (int s = 0; s < 6; ++s)
      linears.push_back({pfx + targets[s].suffix, targets[s].out_rows, targets[s].in_cols, 0, lora::BranchKind::kernel, false});
  }

  const lora::File lf{file, strength, lora::Apply::branch};
  const lora::Stack stack = lora::open(std::span(&lf, 1), linears);
  if (!stack.stats.empty() && stack.stats[0].skipped_tensors > 0) {
    const std::string sample = stack.stats[0].skipped_samples.empty() ? "" : stack.stats[0].skipped_samples[0];
    throw std::runtime_error(file.string() + ": unexpected tensor '" + sample + "' in ref-row LoRA");
  }

  auto rb = std::unique_ptr<RefLora>(new RefLora());
  rb->dims_ = dims;
  rb->blocks_.resize(std::size_t(dims.blocks));
  rb->piece_index_.assign(std::size_t(dims.blocks), -1);

  struct CopyJob {
    int block, slot;
    std::string key;
    std::size_t host_off, block_off;
  };
  std::vector<CopyJob> jobs;
  std::size_t total_host = 0;
  for (int b = 0; b < dims.blocks; ++b) {
    BlockMeta& bm = rb->blocks_[b];
    bm.host_off = total_host;
    std::size_t off = 0;
    for (int s = 0; s < 6; ++s) {
      const std::string& key = linears[std::size_t(b) * 6 + s].key;
      const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::branch, key);
      if (bytes == 0) continue;
      jobs.push_back({b, s, key, bm.host_off + off, off});
      off = round_up(off + bytes, k_align);
    }
    bm.bytes = off;
    rb->slot_bytes_ = std::max(rb->slot_bytes_, off);
    total_host += off;
  }
  if (total_host == 0)
    throw std::runtime_error(file.string() + ": contains no " + std::string(dims.ref_block_prefix) + " LoRA weights");

  constexpr std::size_t k_pin_headroom_bytes = std::size_t(512) << 20;
  rb->pinned_ = try_pin(total_host, k_pin_headroom_bytes);

  const int n_threads = std::min<int>(8, std::max<int>(1, int(std::thread::hardware_concurrency())));
  std::vector<std::thread> workers;
  std::mutex err_mu;
  std::exception_ptr worker_err;
  for (int t = 0; t < n_threads; ++t) {
    workers.emplace_back([&, t] {
      try {
        for (std::size_t i = std::size_t(t); i < jobs.size(); i += std::size_t(n_threads)) {
          const CopyJob& j = jobs[i];
          const auto fs = lora::read_factors_host(stack, lora::Apply::branch, j.key, rb->pinned_->data() + j.host_off,
                                                  std::uintptr_t(j.block_off), nullptr);
          if (fs.size() != 1 || fs[0].kind != lora::AdapterKind::lora)
            throw std::runtime_error(file.string() + ": LoKr supports :fold and :branch only.");
          lora::Factors f = fs[0];
          if (j.slot < 3) f.row_offset = j.slot * dims.inner_dim();
          rb->blocks_[j.block].slots[j.slot] = f;
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(err_mu);
        if (!worker_err) worker_err = std::current_exception();
      }
    });
  }
  for (std::thread& w : workers) w.join();
  if (worker_err) std::rethrow_exception(worker_err);

  rb->slot_stride_ = round_up(rb->slot_bytes_, k_align);
  for (int b = 0; b < dims.blocks; ++b) {
    if (rb->blocks_[b].bytes == 0) continue;
    rb->piece_index_[b] = int(rb->active_blocks_.size());
    rb->active_blocks_.push_back(b);
  }
  return rb;
}

RefLora::~RefLora() = default;

void RefLora::ensure_stream() {
  if (copy_stream_) return;
  auto cs = gpu::Stream::create(true, true);
  auto se = gpu::Event::create(cudaEventDisableTiming);
  std::array<gpu::Event, 2> cp{gpu::Event::create(cudaEventDisableTiming),
                               gpu::Event::create(cudaEventDisableTiming)};
  std::array<gpu::Event, 2> fr{gpu::Event::create(cudaEventDisableTiming),
                               gpu::Event::create(cudaEventDisableTiming)};
  start_ev_ = std::move(se);
  copied_ = std::move(cp);
  freed_ = std::move(fr);
  copy_stream_ = std::move(cs);
}

void RefLora::issue_copies() {
  const int remaining = int(active_blocks_.size()) - ring_start_;
  for (; issued_ < remaining && issued_ < released_ + 2; ++issued_) {
    const int slot = issued_ & 1;
    if (issued_ >= 2) CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, freed_[slot]));
    const BlockMeta& bm = blocks_[active_blocks_[ring_start_ + issued_]];
    CUDA_CHECK(cudaMemcpyAsync(ring_base_ + std::size_t(slot) * slot_stride_, pinned_->data() + bm.host_off,
                               bm.bytes, cudaMemcpyHostToDevice, copy_stream_));
    CUDA_CHECK(cudaEventRecord(copied_[slot], copy_stream_));
  }
}

std::size_t RefLora::max_branch_ws_bytes(int strip_rows) const {
  std::size_t peak = 0;
  const int inner = dims_.inner_dim(), qkv_dim = dims_.qkv_dim();
  for (int b : active_blocks_) {
    const auto& s = blocks_[b].slots;
    lora::Factors qkv[3];
    int nq = 0;
    for (int i = 0; i < 3; ++i)
      if (s[i].lora.rank > 0) qkv[nq++] = s[i];
    if (nq > 0)
      peak = std::max(peak, lora::branch_scratch_bytes(std::span(qkv, std::size_t(nq)), strip_rows, dims_.hidden,
                                                       linear::Input::plain, false, qkv_dim));
    if (s[3].lora.rank > 0) {
      peak = std::max(peak, lora::branch_scratch_bytes(std::span(&s[3], 1), strip_rows, inner, linear::Input::plain,
                                                       true, dims_.hidden));
    }
    if (s[4].lora.rank > 0) {
      peak = std::max(peak, lora::branch_scratch_bytes(std::span(&s[4], 1), strip_rows, dims_.hidden,
                                                       linear::Input::plain, false, 2 * dims_.ffn));
    }
    if (s[5].lora.rank > 0) {
      peak = std::max(peak, lora::branch_scratch_bytes(std::span(&s[5], 1), strip_rows, dims_.ffn,
                                                       linear::Input::swiglu, true, dims_.hidden));
      peak = std::max(peak, lora::branch_scratch_bytes(std::span(&s[5], 1), strip_rows, dims_.ffn,
                                                       linear::Input::plain, true, dims_.hidden));
    }
  }
  return peak;
}

std::size_t RefLora::scratch_bytes(int ref_rows) const {
  if (ref_rows <= 0 || slot_stride_ == 0) return 0;
  const int strip = std::min(ref_rows, k_strip_max);
  Bump b = Bump::measure();
  carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  return b.bytes();
}

RefBlock RefLora::acquire(int block, void* scratch, cudaStream_t compute) {
  if (!has_block(block)) return {};
  ensure_stream();
  const int idx = piece_index_[block];
  auto* ring_base = static_cast<std::byte*>(scratch);
  if (ring_base_ != ring_base || idx != ring_next_ || compute_ != compute) {
    if (issued_ > released_) gpu::sync_setup(copy_stream_);
    CUDA_CHECK(cudaEventRecord(start_ev_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, start_ev_));
    ring_base_ = ring_base; compute_ = compute; ring_start_ = idx; ring_next_ = idx; issued_ = 0; released_ = 0;
    issue_copies();
  }
  issue_copies();
  const int slot = (idx - ring_start_) & 1;
  CUDA_CHECK(cudaStreamWaitEvent(compute, copied_[slot]));
  const std::uintptr_t slot_va = reinterpret_cast<std::uintptr_t>(ring_base_ + std::size_t(slot) * slot_stride_);
  const BlockMeta& bm = blocks_[block];
  auto at = [&](int s) {
    return bm.slots[s].lora.rank > 0 ? lora::rebase(bm.slots[s], 0, slot_va) : lora::Factors{};
  };
  return {at(0), at(1), at(2), at(3), at(4), at(5)};
}

void RefLora::sync() const {
  if (copy_stream_) gpu::sync_setup(copy_stream_);
  ring_next_ = -1; issued_ = 0; released_ = 0;
}

void RefLora::release(int block, cudaStream_t compute) {
  if (!has_block(block)) return;
  const int idx = piece_index_[block];
  if (copy_stream_ && idx == ring_next_) {
    CUDA_CHECK(cudaEventRecord(freed_[(idx - ring_start_) & 1], compute));
    ++released_; ++ring_next_;
    issue_copies();
  }
}

void RefLora::add_qkv(const RefBlock& blk, const linear::Norm& norm1, const __nv_bfloat16* h, int ref_begin, int ref_end,
                      __nv_bfloat16* qkv, void* scratch, cudaStream_t stream, int qkv_row_offset) const {
  if (!blk.has_qkv() || ref_end <= ref_begin) return;
  const int strip = std::min(ref_end - ref_begin, k_strip_max);
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  const ScratchView sv = carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  lora::Factors fs[3];
  int nq = 0;
  for (const lora::Factors& f : {blk.q, blk.k, blk.v})
    if (RefBlock::active(f)) fs[nq++] = f;
  const int qkv_dim = dims_.qkv_dim();
  for (int r0 = ref_begin; r0 < ref_end; r0 += k_strip_max) {
    const int m = std::min(k_strip_max, ref_end - r0);
    norm::ada_norm_slice(const_cast<__nv_bfloat16*>(h), nullptr, nullptr, norm1.weight, norm1.eps, norm1.shift,
                         norm1.scale, norm1.stride, norm1.ranges, norm1.count, r0, m, dims_.hidden, false, sv.norm_act,
                         stream, norm1.row_mod);
    lora::branch(std::span(fs, std::size_t(nq)), linear::Input::plain, sv.norm_act, m, dims_.hidden,
                 qkv + std::size_t(r0 - qkv_row_offset) * std::size_t(qkv_dim), sv.branch_ws, stream, qkv_dim);
  }
}

void RefLora::add_out(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                      __nv_bfloat16* y, void* scratch, cudaStream_t stream) const {
  if (!RefBlock::active(blk.out) || ref_end <= ref_begin) return;
  const int strip = std::min(ref_end - ref_begin, k_strip_max);
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  const ScratchView sv = carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  run_branch_strips(blk.out, linear::Input::plain, attn, 0, ref_begin, ref_end, dims_.inner_dim(), dims_.hidden, y,
                    nullptr, sv.branch_ws, stream);
}

void RefLora::add_out_gate(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                           const linear::Gate& gate, void* scratch, cudaStream_t stream) const {
  if (!RefBlock::active(blk.out) || ref_end <= ref_begin) return;
  const int strip = std::min(ref_end - ref_begin, k_strip_max);
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  const ScratchView sv = carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  run_branch_strips(blk.out, linear::Input::plain, attn, 0, ref_begin, ref_end, dims_.inner_dim(), dims_.hidden,
                    nullptr, &gate, sv.branch_ws, stream);
}

void RefLora::add_fc1(const RefBlock& blk, const linear::Norm& norm2, const __nv_bfloat16* h, int chunk_begin,
                      int chunk_rows, int ref_begin, int ref_end, __nv_bfloat16* fc1_chunk, void* scratch,
                      cudaStream_t stream) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!RefBlock::active(blk.fc1) || r_hi <= r_lo) return;
  const int strip = std::min(r_hi - r_lo, k_strip_max);
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  const ScratchView sv = carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  const std::span<const lora::Factors> fs(&blk.fc1, 1);
  for (int r0 = r_lo; r0 < r_hi; r0 += k_strip_max) {
    const int m = std::min(k_strip_max, r_hi - r0);
    norm::ada_norm_slice(const_cast<__nv_bfloat16*>(h), nullptr, nullptr, norm2.weight, norm2.eps, norm2.shift,
                         norm2.scale, norm2.stride, norm2.ranges, norm2.count, r0, m, dims_.hidden, false, sv.norm_act,
                         stream, norm2.row_mod);
    lora::branch(fs, linear::Input::plain, sv.norm_act, m, dims_.hidden,
                 fc1_chunk + std::size_t(r0 - chunk_begin) * (2 * std::size_t(dims_.ffn)), sv.branch_ws, stream,
                 2 * dims_.ffn);
  }
}

void RefLora::add_fc2(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                      int ref_begin, int ref_end, __nv_bfloat16* y_chunk, void* scratch, cudaStream_t stream,
                      linear::Input input) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!RefBlock::active(blk.fc2) || r_hi <= r_lo) return;
  const int strip = std::min(r_hi - r_lo, k_strip_max);
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  const ScratchView sv = carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  run_branch_strips(blk.fc2, input, fc1_chunk, chunk_begin, r_lo, r_hi, dims_.ffn, dims_.hidden, y_chunk, nullptr,
                    sv.branch_ws, stream);
}

void RefLora::add_fc2_gate(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                           int ref_begin, int ref_end, const linear::Gate& gate, void* scratch, cudaStream_t stream,
                           linear::Input input) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!RefBlock::active(blk.fc2) || r_hi <= r_lo) return;
  const int strip = std::min(r_hi - r_lo, k_strip_max);
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  const ScratchView sv = carve_scratch(b, slot_stride_, strip, dims_.hidden, max_branch_ws_bytes(strip));
  run_branch_strips(blk.fc2, input, fc1_chunk, chunk_begin, r_lo, r_hi, dims_.ffn, dims_.hidden, nullptr, &gate,
                    sv.branch_ws, stream);
}

}
