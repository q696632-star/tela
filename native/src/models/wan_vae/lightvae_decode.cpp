#include "models/wan_vae/wan_vae.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace tela::wan_vae {
namespace {

constexpr int k_light_tile_px = 1024;
constexpr int k_full_tile_px = 384;
constexpr int k_dec_tile_overlap_px = 64;

void run_up_stage(nn::Ctx& c, const detail::StageWeights& stage, const __nv_bfloat16* x_in, int t_in, int h_in,
                  int w_in, __nv_bfloat16* out, CacheSlot* slots, int& slot_idx, bool first_chunk,
                  cudaStream_t stream) {
  auto sc = c.scope();
  const __nv_bfloat16* cur =
      detail::run_stage_blocks(c, stage, x_in, t_in, h_in, w_in, out, slots, slot_idx, true, stream);

  if (!stage.has_resample) return;

  int cur_t = t_in;
  nn::Tensor<__nv_bfloat16> t_up{};
  if (stage.temporal) {
    CacheSlot* ts = slots != nullptr ? &slots[slot_idx++] : nullptr;
    if (first_chunk) {
      if (!c.is_measuring() && ts != nullptr) {
        ts->kind = CacheKind::rep;
        ts->frames = 0;
      }
    } else {
      t_up = c.alloc<__nv_bfloat16>(t_in * 2 * h_in * w_in, stage.out_c);
      detail::run_causal_conv3d(c, stage.resample.time_conv, cur, t_in, h_in, w_in, t_up.data, ts, true, true, stream);
      cur = t_up.data;
      cur_t = t_in * 2;
    }
  }

  detail::run_conv2d(c, stage.resample.spatial, cur, cur_t, h_in, w_in, 1, 1, 1, out, stream, true);

  if (!c.is_measuring()) {
    const int factor_t = stage.temporal ? 2 : 1;
    ops::dup_up_3d(x_in, out, t_in, h_in, w_in, stage.in_c, stage.out_c, factor_t, 2, first_chunk, true, stream);
  }
}

void run_decoder_step(nn::Ctx& c, const Config& cfg, const detail::DecoderWeights& w, const __nv_bfloat16* z_step,
                      int lat_h, int lat_w, __nv_bfloat16* out_patch, CacheSlot* slots, bool first_chunk,
                      cudaStream_t stream) {
  auto sc = c.scope();
  int slot_idx = 0;
  int t = 1;
  int h = lat_h;
  int wd = lat_w;

  const int mid_c = cfg.dec_dim * cfg.dim_mult[3];
  std::size_t ping_elems = std::size_t(h) * wd * mid_c;
  std::size_t pong_elems = ping_elems;
  {
    int pt = 1, phs = h, pws = wd;
    for (int s = 0; s < 4; ++s) {
      const detail::StageWeights& stg = w.stages[std::size_t(s)];
      if (stg.has_resample) {
        if (stg.temporal && !first_chunk) pt *= 2;
        phs *= 2;
        pws *= 2;
      }
      const std::size_t elems = std::size_t(pt) * phs * pws * stg.out_c;
      if ((s & 1) == 0) ping_elems = std::max(ping_elems, elems);
      else pong_elems = std::max(pong_elems, elems);
    }
    const std::size_t head_elems = std::size_t(pt) * phs * pws * (cfg.dec_dim * cfg.dim_mult[0]);
    ping_elems = std::max(ping_elems, head_elems);
    pong_elems = std::max(pong_elems, head_elems);
  }

  auto x_c2 = c.alloc<__nv_bfloat16>(h * wd, cfg.z_dim);
  detail::run_conv1x1(c, w.conv2, z_step, h * wd, x_c2.data, nullptr, stream);

  auto* ping = static_cast<__nv_bfloat16*>(c.alloc_ws(ping_elems * sizeof(__nv_bfloat16)).data);
  auto* pong = static_cast<__nv_bfloat16*>(c.alloc_ws(pong_elems * sizeof(__nv_bfloat16)).data);

  CacheSlot* s_in = slots != nullptr ? &slots[slot_idx++] : nullptr;
  detail::run_causal_conv3d(c, w.conv_in, x_c2.data, t, h, wd, ping, s_in, true, false, stream);
  detail::run_res_block(c, w.mid0, ping, t, h, wd, pong, slots, slot_idx, true, stream);
  detail::run_attn_block(c, w.mid_attn, pong, t, h, wd, ping, stream);
  detail::run_res_block(c, w.mid2, ping, t, h, wd, pong, slots, slot_idx, true, stream);

  __nv_bfloat16* cur = pong;
  __nv_bfloat16* alt = ping;
  for (int s = 0; s < 4; ++s) {
    const detail::StageWeights& stg = w.stages[std::size_t(s)];
    const int t_next = (stg.has_resample && stg.temporal && !first_chunk) ? (t * 2) : t;
    const int h_next = stg.has_resample ? (h * 2) : h;
    const int w_next = stg.has_resample ? (wd * 2) : wd;
    run_up_stage(c, stg, cur, t, h, wd, alt, slots, slot_idx, first_chunk, stream);
    std::swap(cur, alt);
    t = t_next;
    h = h_next;
    wd = w_next;
  }

  const int head_c = cfg.dec_dim * cfg.dim_mult[0];
  if (!c.is_measuring()) ops::rms_norm_3d(cur, w.head_norm.gamma, alt, t * h * wd, head_c, true, stream);
  CacheSlot* s_head = slots != nullptr ? &slots[slot_idx++] : nullptr;
  detail::run_causal_conv3d(c, w.conv_head, alt, t, h, wd, out_patch, s_head, true, false, stream);
}

void decode_impl(nn::Ctx& c, const Config& cfg, const detail::DecoderWeights& w, int device, const float* latent_cthw,
                 int lat_t, int lat_h, int lat_w, float* rgb_tchw, StreamState* state, bool force_non_first_measure,
                 int tile_px, cudaStream_t stream) {
  TELA_CHECK(lat_t > 0 && lat_h > 0 && lat_w > 0, "wan_vae::Decoder: invalid latent dimensions");
  if (!c.is_measuring()) {
    TELA_CHECK(latent_cthw != nullptr && rgb_tchw != nullptr, "wan_vae::Decoder: null I/O buffer");
  }

  const int full_h = lat_h * k_spatial_ratio;
  const int full_w = lat_w * k_spatial_ratio;
  const int default_tile = (cfg.dec_dim >= 192) ? k_full_tile_px : k_light_tile_px;
  const int eff_tile = tile_px > 0 ? tile_px : default_tile;
  const detail::TileGrid grid = detail::build_tile_grid(full_h, full_w, eff_tile, k_dec_tile_overlap_px);
  const int th_lat = grid.tile_h / k_spatial_ratio;
  const int tw_lat = grid.tile_w / k_spatial_ratio;
  const int ph = grid.tile_h / 2;
  const int pw = grid.tile_w / 2;
  const bool fresh = !force_non_first_measure && (state == nullptr || !state->started());
  const int out_frames = fresh ? (1 + (lat_t - 1) * k_temporal_ratio) : (lat_t * k_temporal_ratio);

  if (!c.is_measuring() && state != nullptr) {
    state->ensure_configured(cfg, true, grid.ny * grid.nx, th_lat, tw_lat, device, stream);
  }

  auto outer = c.scope();
  auto weight_acc = grid.tiled ? c.alloc<float>(full_h, full_w) : nn::Tensor<float>{};
  if (!c.is_measuring() && grid.tiled) {
    const std::size_t rgb_bytes = std::size_t(out_frames) * 3 * full_h * full_w * sizeof(float);
    CUDA_CHECK(cudaMemsetAsync(rgb_tchw, 0, rgb_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(weight_acc.data, 0, weight_acc.bytes(), stream));
  }

  std::vector<CacheSlot> temp_slots;
  if (state == nullptr) temp_slots = detail::carve_temp_slots(c, cfg, true, th_lat, tw_lat);

  const int max_step_t = (fresh && lat_t == 1) ? 1 : k_temporal_ratio;
  auto z_tile = c.alloc<__nv_bfloat16>(th_lat * tw_lat, cfg.z_dim);
  auto dec_patch = c.alloc<__nv_bfloat16>(max_step_t * ph * pw, k_patch_channels);

  const std::size_t rgb_frame_elems = std::size_t(3) * full_h * full_w;
  for (int iy = 0; iy < grid.ny; ++iy) {
    for (int ix = 0; ix < grid.nx; ++ix) {
      const int tile_idx = iy * grid.nx + ix;
      CacheSlot* slots = detail::prepare_tile_slots(c, state, temp_slots, tile_idx);

      const int y0_lat = grid.ty.start[std::size_t(iy)] / k_spatial_ratio;
      const int x0_lat = grid.tx.start[std::size_t(ix)] / k_spatial_ratio;
      const ops::FeatherSpec feather = detail::feather_for_tile(grid, iy, ix, 1);

      for (int i = 0; i < lat_t; ++i) {
        const bool first_chunk = fresh && (i == 0);
        const int t_step = first_chunk ? 1 : k_temporal_ratio;
        const int frame_off = fresh ? (i == 0 ? 0 : 1 + (i - 1) * k_temporal_ratio) : (i * k_temporal_ratio);
        if (!c.is_measuring()) {
          ops::denormalize_latent(latent_cthw, w.mean, w.std_dev, z_tile.data, i, lat_t, lat_h, lat_w, y0_lat, x0_lat,
                                  th_lat, tw_lat, cfg.z_dim, stream);
        }
        run_decoder_step(c, cfg, w, z_tile.data, th_lat, tw_lat, dec_patch.data, slots, first_chunk, stream);
        if (!c.is_measuring()) {
          float* w_ptr = (grid.tiled && i == 0) ? weight_acc.data : nullptr;
          ops::unpatchify2(dec_patch.data, rgb_tchw + std::size_t(frame_off) * rgb_frame_elems, w_ptr, t_step, full_h,
                           full_w, grid.tile_h, grid.tile_w, feather, grid.tiled, true, stream);
        }
      }
      if (c.is_measuring()) break;
    }
    if (c.is_measuring()) break;
  }

  if (!c.is_measuring() && grid.tiled) {
    ops::normalize_feathered(rgb_tchw, weight_acc.data, out_frames, 3, full_h, full_w, stream);
  }
  if (!c.is_measuring() && state != nullptr) state->mark_started();
}

}

struct Decoder::Impl {
  Config cfg{};
  int device = -1;
  Arena weights_arena;
  detail::DecoderWeights w{};
  bool loaded = false;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    weights_arena.release();
  }
};

Decoder::Decoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Decoder::~Decoder() noexcept = default;

std::unique_ptr<Decoder> Decoder::load(const std::filesystem::path& path, cudaStream_t stream) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  gpu::DeviceGuard dg(dev);
  const Safetensors st(path);
  auto impl = std::make_unique<Impl>();
  impl->cfg = Config::load(st);
  impl->device = dev;
  detail::load_decoder_weights(st, impl->cfg, impl->weights_arena, impl->w, stream);
  impl->loaded = true;
  return std::unique_ptr<Decoder>(new Decoder(std::move(impl)));
}

void Decoder::free_vram(cudaStream_t stream) {
  if (!impl_ || !impl_->loaded) return;
  gpu::DeviceGuard dg(impl_->device);
  gpu::drain_teardown(stream);
  impl_->weights_arena.release();
  impl_->loaded = false;
}

bool Decoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const Config& Decoder::config() const noexcept { return impl_->cfg; }

int Decoder::output_frames(int lat_t, const StreamState* state) noexcept {
  if (lat_t <= 0) return 0;
  if (state != nullptr && state->started()) return lat_t * k_temporal_ratio;
  return 1 + (lat_t - 1) * k_temporal_ratio;
}

std::size_t Decoder::scratch_bytes(int lat_t, int lat_h, int lat_w, bool has_external_state, int tile_px) const {
  TELA_CHECK(is_loaded(), "wan_vae::Decoder: weights not loaded");
  nn::Ctx m = nn::Ctx::measure();
  StreamState dummy;
  decode_impl(m, impl_->cfg, impl_->w, impl_->device, nullptr, lat_t, lat_h, lat_w, nullptr,
              has_external_state ? &dummy : nullptr, has_external_state, tile_px, nullptr);
  return m.total_bytes();
}

void Decoder::decode(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w, float* rgb_tchw,
                     StreamState* state, cudaStream_t stream, int tile_px) const {
  TELA_CHECK(is_loaded(), "wan_vae::Decoder: weights not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : c.stream;
  decode_impl(c, impl_->cfg, impl_->w, impl_->device, latent_cthw, lat_t, lat_h, lat_w, rgb_tchw, state, false, tile_px,
              s);
}

}
