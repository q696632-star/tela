#include "core/safetensors.h"
#include "models/h3/request.h"
#include "tela/engine.h"

#include "core/os.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

struct Options {
  fs::path request, steps, previous, save;
  std::vector<std::string> engine;
  std::vector<double> bar_step;
  double bar_final = -1;
  int dense_steps = 2;
};

Options parse_args(int argc, char** argv) {
  const char* usage = "usage: tela-validate --request r.safetensors --steps steps.safetensors --bar-step <rel L2> --bar-final <rel L2> "
                      "[--option key=value ...] [--dense-steps n] [--save file] [--previous file]";
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view key = argv[i];
    if (i + 1 >= argc) throw std::runtime_error(usage);
    const std::string value = argv[++i];
    if (key == "--request") options.request = value;
    else if (key == "--steps") options.steps = value;
    else if (key == "--previous") options.previous = value;
    else if (key == "--save") options.save = value;
    else if (key == "--option") options.engine.push_back(value);
    else if (key == "--bar-step") {
      for (std::size_t from = 0, to = 0; to != std::string::npos; from = to + 1) {
        to = value.find(',', from);
        options.bar_step.push_back(std::stod(value.substr(from, to == std::string::npos ? to : to - from)));
      }
    }
    else if (key == "--bar-final") options.bar_final = std::stod(value);
    else if (key == "--dense-steps") options.dense_steps = std::stoi(value);
    else throw std::runtime_error(usage);
  }
  if (options.request.empty() || options.steps.empty() || options.bar_step.empty() || options.bar_final < 0) throw std::runtime_error(usage);
  return options;
}

class Engine {
 public:
  explicit Engine(const std::vector<std::string>& options) {
    std::vector<const char*> pairs;

    pairs.push_back("quant=dit=int8");
    for (const std::string& option : options) pairs.push_back(option.c_str());
    handle_ = tela_open(pairs.data(), int(pairs.size()));
    if (!handle_) throw std::runtime_error(tela_error(nullptr));
  }
  ~Engine() { tela_close(handle_); }
  Engine(const Engine&) = delete;

  void set(const std::string& pair) {
    const char* text = pair.c_str();
    if (tela_set(handle_, &text, 1)) throw std::runtime_error(tela_error(handle_));
  }

  struct Render {
    std::vector<float> video;
    double sample_ms;
  };
  Render render(const fs::path& request) {
    tela_inputs inputs{};
    const std::string path = request.string();
    inputs.request = path.c_str();
    tela_outputs out{};
    if (tela_render(handle_, &inputs, &out)) throw std::runtime_error(tela_error(handle_));
    return {{out.latent, out.latent + out.latent_floats}, out.sample_ms};
  }

 private:
  tela_engine* handle_ = nullptr;
};

std::vector<float> take(const Safetensors& file, const std::string& name, std::size_t floats) {
  const TensorView& view = file.at(name);
  if (view.dtype != Dtype::f32 || view.bytes != floats * sizeof(float)) throw std::runtime_error(name + ": not " + std::to_string(floats) + " floats");
  std::vector<float> out(floats);
  std::memcpy(out.data(), view.data, view.bytes);
  return out;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) throw std::runtime_error("latent sizes differ: " + std::to_string(got.size()) + " and " + std::to_string(want.size()));
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = double(got[i]) - want[i];
    diff += d * d, norm += double(want[i]) * want[i];
  }
  return std::sqrt(diff / norm);
}

class Scratch {
 public:
  Scratch() : path_(fs::temp_directory_path() / ("tela-validate-" + std::to_string(os::process_id()) + ".safetensors")) {}
  ~Scratch() { std::error_code ignored; fs::remove(path_, ignored); }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

}

int main(int argc, char** argv) {
  try {
    const Options options = parse_args(argc, argv);
    const model::Request base = engine::request::read(options.request);
    const Safetensors reference(options.steps);
    const int steps = int(base.sigmas.size()) - 1;
    if (options.bar_step.size() != 1 && int(options.bar_step.size()) != steps) throw std::runtime_error("--bar-step takes one value or one per step (" + std::to_string(steps) + ")");
    const std::size_t video_floats = base.video.size();
    Engine engine(options.engine);
    std::vector<std::pair<std::string, std::vector<float>>> latents;
    std::string first_over;
    int first_step = steps + 1;
    const auto judge = [&](const char* kind, int step, bool is_dense, double error, double bar, double sample_ms, double second) {
      const bool is_ok = error <= bar;
      std::printf("{\"kind\": \"%s\", \"step\": %d, \"dense\": %s, \"rel_l2\": %.6g, \"bar\": %.6g, \"is_ok\": %s, \"second_rel_l2\": %.6g, \"sample_ms\": %.1f}\n",
                  kind, step, is_dense ? "true" : "false", error, bar, is_ok ? "true" : "false", second, sample_ms);
      if (!is_ok && step < first_step) first_step = step, first_over = std::string(kind) + " step " + std::to_string(step) + ": " + std::to_string(error) + " > " + std::to_string(bar);
    };

    const Engine::Render free = engine.render(options.request);
    const std::vector<float> final_video = take(reference, "step" + std::to_string(steps - 1) + ".next_video", video_floats);
    judge("free-run", steps, false, rel_l2(free.video, final_video), options.bar_final, free.sample_ms, 0);
    latents.emplace_back("free-run", free.video);

    model::Request forced = base;
    forced.step_noise_video.clear(), forced.step_noise_audio.clear();
    Scratch scratch;
    bool is_dense_set = false, is_spark_set = false;
    for (int step = 0; step < steps; ++step) {
      const std::string at = "step" + std::to_string(step) + ".";
      const bool is_dense = step < options.dense_steps;
      if (is_dense && !is_dense_set) engine.set("spark-warmup=1"), is_dense_set = true;
      if (!is_dense && !is_spark_set) engine.set("spark-warmup=0"), is_spark_set = true;
      forced.video = take(reference, at + "x_video", video_floats);
      forced.audio = take(reference, at + "x_audio", base.audio.size());

      forced.sigmas = {base.sigmas[step], 0.f};
      engine::request::write(forced, scratch.path());
      const Engine::Render render = engine.render(scratch.path());
      std::vector<float> next = render.video;
      const float sigma_next = base.sigmas[step + 1];
      if (sigma_next > 0.f)
        for (std::size_t i = 0; i < next.size(); ++i) next[i] = sigma_next * base.step_noise_video[step][i] + (1.f - sigma_next) * next[i];
      judge("teacher-forced", step + 1, is_dense, rel_l2(next, take(reference, at + "next_video", video_floats)),
            options.bar_step[options.bar_step.size() == 1 ? 0 : step],
            render.sample_ms, rel_l2(render.video, take(reference, at + "denoised_video", video_floats)));
      latents.emplace_back("teacher-forced-" + std::to_string(step + 1), std::move(next));
    }

    if (!options.save.empty()) {
      std::vector<std::pair<std::string, TensorView>> tensors;
      for (const auto& [name, values] : latents)
        tensors.push_back({name, {Dtype::f32, {std::int64_t(values.size())}, reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(float)}});
      write_safetensors(options.save, tensors);
    }
    if (!options.previous.empty()) {
      const Safetensors previous(options.previous);
      for (const auto& [name, values] : latents) {
        const TensorView& view = previous.at(name);
        const bool is_equal = view.bytes == values.size() * sizeof(float) && std::memcmp(view.data, values.data(), view.bytes) == 0;
        std::printf("{\"kind\": \"previous\", \"name\": \"%s\", \"is_bit_equal\": %s}\n", name.c_str(), is_equal ? "true" : "false");
        if (!is_equal && first_over.empty()) first_over = name + " is not bit-equal to the previous build";
      }
    }
    if (first_over.empty()) return 0;
    std::fprintf(stderr, "tela-validate: first over the bar: %s\n", first_over.c_str());
    return 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela-validate: %s\n", error.what());
    return 2;
  }
}
