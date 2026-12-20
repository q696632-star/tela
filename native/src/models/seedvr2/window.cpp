#include "models/seedvr2/window.h"

#include "core/math.h"
#include "models/seedvr2/config.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace tela::models::seedvr2 {

int round_half_to_even(double v) noexcept {
  const double fl = std::floor(v);
  const double frac = v - fl;
  if (frac < 0.5) return static_cast<int>(fl);
  if (frac > 0.5) return static_cast<int>(fl) + 1;
  const auto n = static_cast<long long>(fl);
  return static_cast<int>((n & 1LL) == 0 ? n : (n + 1LL));
}

std::pair<int, int> pad_spatial_dims(int h, int w, int factor) noexcept {
  const int pad_h = (factor - (h % factor)) % factor;
  const int pad_w = (factor - (w % factor)) % factor;
  return {h + pad_h, w + pad_w};
}

int pad_temporal_frames(int frames) noexcept {
  if (frames <= 1) return std::max(frames, 0);
  if (frames <= 4) return 5;
  const int rem = (frames - 1) % 4;
  return rem == 0 ? frames : (frames + (4 - rem));
}

std::vector<WindowSlice> make_windows(int t, int h, int w, bool shifted) {
  if (t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("seedvr2::make_windows: dims must be positive");
  const double scale = std::sqrt(double(k_720p_ref_area) / (double(h) * double(w)));
  const int resized_h = std::max(1, round_half_to_even(double(h) * scale));
  const int resized_w = std::max(1, round_half_to_even(double(w) * scale));
  const int wh = std::max(1, (resized_h + k_win_nh - 1) / k_win_nh);
  const int ww = std::max(1, (resized_w + k_win_nw - 1) / k_win_nw);
  const int wt = std::max(1, (std::min(t, k_max_temporal_window) + k_win_nt - 1) / k_win_nt);

  std::vector<WindowSlice> out;
  if (!shifted) {
    const int nt = (t + wt - 1) / wt;
    const int nh = (h + wh - 1) / wh;
    const int nw = (w + ww - 1) / ww;
    out.reserve(static_cast<std::size_t>(nt) * nh * nw);
    for (int iw = 0; iw < nw; ++iw) {
      const int w0 = iw * ww;
      const int w1 = std::min((iw + 1) * ww, w);
      if (w1 <= w0) continue;
      for (int ih = 0; ih < nh; ++ih) {
        const int h0 = ih * wh;
        const int h1 = std::min((ih + 1) * wh, h);
        if (h1 <= h0) continue;
        for (int it = 0; it < nt; ++it) {
          const int t0 = it * wt;
          const int t1 = std::min((it + 1) * wt, t);
          if (t1 <= t0) continue;
          out.push_back({t0, t1, h0, h1, w0, w1});
        }
      }
    }
    return out;
  }

  const double st = (wt < t) ? 0.5 : 0.0;
  const double sh = (wh < h) ? 0.5 : 0.0;
  const double sw = (ww < w) ? 0.5 : 0.0;
  const int nt = (st > 0.0) ? (static_cast<int>(std::ceil((double(t) - st) / double(wt))) + 1) : 1;
  const int nh = (sh > 0.0) ? (static_cast<int>(std::ceil((double(h) - sh) / double(wh))) + 1) : 1;
  const int nw = (sw > 0.0) ? (static_cast<int>(std::ceil((double(w) - sw) / double(ww))) + 1) : 1;
  out.reserve(static_cast<std::size_t>(nt) * nh * nw);
  for (int iw = 0; iw < nw; ++iw) {
    const int w0 = std::max(static_cast<int>((double(iw) - sw) * double(ww)), 0);
    const int w1 = std::min(static_cast<int>((double(iw) - sw + 1.0) * double(ww)), w);
    if (w1 <= w0) continue;
    for (int ih = 0; ih < nh; ++ih) {
      const int h0 = std::max(static_cast<int>((double(ih) - sh) * double(wh)), 0);
      const int h1 = std::min(static_cast<int>((double(ih) - sh + 1.0) * double(wh)), h);
      if (h1 <= h0) continue;
      for (int it = 0; it < nt; ++it) {
        const int t0 = std::max(static_cast<int>((double(it) - st) * double(wt)), 0);
        const int t1 = std::min(static_cast<int>((double(it) - st + 1.0) * double(wt)), t);
        if (t1 <= t0) continue;
        out.push_back({t0, t1, h0, h1, w0, w1});
      }
    }
  }
  return out;
}

WindowPlan build_window_plan(int t, int h, int w, int txt_len, bool shifted) {
  if (txt_len <= 0) throw std::invalid_argument("seedvr2::build_window_plan: txt_len must be positive");
  WindowPlan plan;
  plan.t = t;
  plan.h = h;
  plan.w = w;
  plan.txt_len = txt_len;
  plan.shifted = shifted;
  plan.windows = make_windows(t, h, w, shifted);
  plan.num_windows = static_cast<int>(plan.windows.size());

  const int total_vid = t * h * w;
  plan.total_rows = total_vid + plan.num_windows * txt_len;
  plan.cu_seqlens.reserve(static_cast<std::size_t>(plan.num_windows) + 1);
  plan.row_meta.reserve(static_cast<std::size_t>(plan.total_rows));
  plan.vid_scatter_src.assign(static_cast<std::size_t>(total_vid), -1);
  plan.txt_win_offsets.reserve(static_cast<std::size_t>(plan.num_windows));

  int cursor = 0;
  plan.cu_seqlens.push_back(0);
  for (const WindowSlice& ws : plan.windows) {
    const auto wt = static_cast<std::int16_t>(ws.ft());
    const auto wh = static_cast<std::int16_t>(ws.fh());
    const auto ww = static_cast<std::int16_t>(ws.fw());
    for (int tt = ws.t0; tt < ws.t1; ++tt) {
      for (int hh = ws.h0; hh < ws.h1; ++hh) {
        for (int ww_i = ws.w0; ww_i < ws.w1; ++ww_i) {
          const int orig_idx = (tt * h + hh) * w + ww_i;
          plan.vid_scatter_src[static_cast<std::size_t>(orig_idx)] = cursor;
          plan.row_meta.push_back(WindowRowMeta{
              orig_idx,
              static_cast<std::int16_t>(tt - ws.t0),
              static_cast<std::int16_t>(hh - ws.h0),
              static_cast<std::int16_t>(ww_i - ws.w0),
              wt,
              wh,
              ww,
              0,
              0,
          });
          ++cursor;
        }
      }
    }
    plan.txt_win_offsets.push_back(cursor);
    for (int p = 0; p < txt_len; ++p) {
      plan.row_meta.push_back(WindowRowMeta{
          p,
          static_cast<std::int16_t>(p),
          0,
          0,
          static_cast<std::int16_t>(txt_len),
          0,
          0,
          1,
          0,
      });
      ++cursor;
    }
    plan.cu_seqlens.push_back(cursor);
  }
  return plan;
}

std::vector<TemporalChunk> make_temporal_chunks(int t_lat, int batch_frames, int overlap, int& effective_overlap) {
  if (t_lat <= 0) throw std::invalid_argument("seedvr2::make_temporal_chunks: t_lat must be positive");
  if (overlap < 0) throw std::invalid_argument("seedvr2::make_temporal_chunks: overlap must be >= 0");
  const int t_pixel = 4 * (t_lat - 1) + 1;
  if (batch_frames <= 0 || t_pixel <= batch_frames) {
    effective_overlap = 0;
    return {{0, t_lat}};
  }
  if ((batch_frames - 1) % 4 != 0)
    throw std::invalid_argument("seedvr2::make_temporal_chunks: batch_frames must be 4n+1");
  const int chunk_lat = (batch_frames - 1) / 4 + 1;
  effective_overlap = std::min(overlap, chunk_lat - 1);
  const int step = chunk_lat - effective_overlap;

  std::vector<TemporalChunk> chunks;
  for (int start = 0; start < t_lat; start += step) {
    const int end = std::min(start + chunk_lat, t_lat);
    chunks.push_back({start, end - start});
    if (end >= t_lat) break;
  }
  return chunks;
}

std::vector<float> hann_crossfade_weights(int fade) {
  if (fade <= 0) return {};
  std::vector<float> w(static_cast<std::size_t>(fade));
  if (fade == 1) {
    w[0] = 1.0f;
    return w;
  }
  for (int i = 0; i < fade; ++i) {
    const double t = double(i) / double(fade - 1);
    const double ramp = std::clamp((t - 1.0 / 3.0) / (1.0 / 3.0), 0.0, 1.0);
    w[static_cast<std::size_t>(i)] = static_cast<float>(0.5 + 0.5 * std::cos(std::numbers::pi * ramp));
  }
  return w;
}

namespace {

std::vector<TileRange> build_grid_tiles(int h, int w, int ny, int nx, int ov, int align) {
  auto axis_ranges = [&](int len, int n) {
    std::vector<std::pair<int, int>> out;
    if (n <= 1) {
      out.push_back({0, len});
      return out;
    }
    const int eff_ov = std::min(ov, std::max(0, len / (n + 1)));
    const int ti = std::min(len, int(round_up(std::size_t((len + (n - 1) * eff_ov + n - 1) / n), std::size_t(align))));
    const int stride = std::max(align, ti - eff_ov);
    for (int p0 = 0; p0 < len; p0 += stride) {
      int p1 = std::min(p0 + ti, len);
      if (p0 > 0 && (p1 - p0) <= eff_ov) break;
      if (p1 == len && p0 > 0) {
        const int aligned_len = int(round_up(std::size_t(p1 - p0), std::size_t(align)));
        p0 = std::max(0, len - aligned_len);
      }
      out.push_back({p0, p1});
      if (p1 >= len) break;
    }
    return out;
  };
  const auto ys = axis_ranges(h, ny);
  const auto xs = axis_ranges(w, nx);
  std::vector<TileRange> out;
  out.reserve(ys.size() * xs.size());
  for (const auto& [y0, y1] : ys)
    for (const auto& [x0, x1] : xs) out.push_back({y0, y1, x0, x1});
  return out;
}

std::vector<float> make_cosine_ramp(int steps) {
  std::vector<float> r(static_cast<std::size_t>(steps), 1.0f);
  if (steps <= 1) {
    if (steps == 1) r[0] = 0.0f;
    return r;
  }
  for (int i = 0; i < steps; ++i) {
    const double t = double(i) / double(steps - 1);
    r[static_cast<std::size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(t * std::numbers::pi));
  }
  return r;
}

}

std::vector<TileRange> build_tile_ranges(int h, int w, int ti_h, int ti_w, int ov_h, int ov_w) {
  const int stride_h = std::max(1, ti_h - ov_h);
  const int stride_w = std::max(1, ti_w - ov_w);
  std::vector<TileRange> out;
  for (int y0 = 0; y0 < h; y0 += stride_h) {
    const int y1 = std::min(y0 + ti_h, h);
    if (y0 > 0 && (y1 - y0) <= ov_h) continue;
    for (int x0 = 0; x0 < w; x0 += stride_w) {
      const int x1 = std::min(x0 + ti_w, w);
      if (x0 > 0 && (x1 - x0) <= ov_w) continue;
      out.push_back({y0, y1, x0, x1});
    }
  }
  return out;
}

std::vector<TileRange> pick_auto_tile_grid(int h, int w, int ov, int align, std::size_t budget_bytes,
                                           const std::function<std::size_t(int, int)>& measure_tile_bytes) {
  if (measure_tile_bytes(h, w) <= budget_bytes) return {{0, h, 0, w}};
  struct Cand {
    int ny, nx;
    std::size_t area;
    std::vector<TileRange> tiles;
    int max_h, max_w;
  };
  std::vector<Cand> cands;
  for (int ny = 1; ny <= 8; ++ny) {
    for (int nx = 1; nx <= 8; ++nx) {
      if (ny == 1 && nx == 1) continue;
      auto tiles = build_grid_tiles(h, w, ny, nx, ov, align);
      std::size_t area = 0;
      int mh = 0, mw = 0;
      for (const TileRange& t : tiles) {
        mh = std::max(mh, t.y1 - t.y0);
        mw = std::max(mw, t.x1 - t.x0);
        area += std::size_t(t.y1 - t.y0) * std::size_t(t.x1 - t.x0);
      }
      cands.push_back({ny, nx, area, std::move(tiles), mh, mw});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.area != b.area) return a.area < b.area;
    return a.tiles.size() < b.tiles.size();
  });
  for (Cand& c : cands) {
    if (measure_tile_bytes(c.max_h, c.max_w) <= budget_bytes) return std::move(c.tiles);
  }
  const int ti = std::max(align * 4, 256);
  return build_tile_ranges(h, w, ti, ti, std::min(ov, ti - align), std::min(ov, ti - align));
}

void accumulate_tile_weights(int tile_h, int tile_w, int ys, int xs, bool has_top, bool has_bottom, bool has_left,
                             bool has_right, int full_w, int blend_ov, std::vector<float>& wh, std::vector<float>& ww,
                             std::vector<float>& weight_acc) {
  const int cur_ov_h = std::min(blend_ov, tile_h / 2);
  const int cur_ov_w = std::min(blend_ov, tile_w / 2);
  wh.assign(static_cast<std::size_t>(tile_h), 1.0f);
  ww.assign(static_cast<std::size_t>(tile_w), 1.0f);
  if (cur_ov_h > 0) {
    const auto r = make_cosine_ramp(cur_ov_h);
    if (has_top) std::copy(r.begin(), r.end(), wh.begin());
    if (has_bottom) {
      for (int i = 0; i < cur_ov_h; ++i) wh[static_cast<std::size_t>(tile_h - cur_ov_h + i)] = 1.0f - r[i];
    }
  }
  if (cur_ov_w > 0) {
    const auto r = make_cosine_ramp(cur_ov_w);
    if (has_left) std::copy(r.begin(), r.end(), ww.begin());
    if (has_right) {
      for (int i = 0; i < cur_ov_w; ++i) ww[static_cast<std::size_t>(tile_w - cur_ov_w + i)] = 1.0f - r[i];
    }
  }
  for (int y = 0; y < tile_h; ++y) {
    const float wy = wh[static_cast<std::size_t>(y)];
    float* w_row = weight_acc.data() + std::size_t(ys + y) * full_w + xs;
    for (int x = 0; x < tile_w; ++x) w_row[x] += wy * ww[static_cast<std::size_t>(x)];
  }
}

}
