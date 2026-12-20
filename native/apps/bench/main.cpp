#include "core/arena.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "tela/engine.h"
#include "samples.h"

#include <nvml.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  bool is_coverage = false;
  double load_seconds = 0;
  int sample_hz = 10;
  std::string request, build = "unknown";
  int runs = 3;
  std::vector<std::string> engine;
};

const std::vector<std::string_view> vendored = {
#include "vendored.inc"
};

void nvml_check(nvmlReturn_t result, const char* expr) {
  if (result != NVML_SUCCESS) throw std::runtime_error(std::string(expr) + ": " + nvmlErrorString(result));
}
#define NVML_CHECK(expr) nvml_check((expr), #expr)

bool nvml_supported(const char* expr, nvmlReturn_t result) {
  if (result == NVML_ERROR_NOT_SUPPORTED) return false;
  nvml_check(result, expr);
  return true;
}

using namespace tela::bench;

class Sampler {
 public:
  explicit Sampler(int hz) : period_(std::chrono::duration<double>(1.0 / hz)) {
    NVML_CHECK(nvmlInit_v2());
    int cuda_device = 0;
    char bus_id[32];
    CUDA_CHECK(cudaGetDevice(&cuda_device));
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, cuda_device));
    NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(bus_id, &device_));
  }
  ~Sampler() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    nvmlShutdown();
  }

  void start() {
    stop_.store(false);
    samples_.clear();
    t0_ = Clock::now();
    energy_start_mj_ = read_energy_mj();
    samples_.push_back(read(t0_));
    thread_ = std::thread([this] {
      for (auto next = t0_ + period_; !stop_.load(); next += period_) {
        std::this_thread::sleep_until(next);
        if (!stop_.load()) samples_.push_back(read(Clock::now()));
      }
    });
  }

  Trace stop() {
    stop_.store(true);
    thread_.join();
    samples_.push_back(read(Clock::now()));
    return {std::move(samples_), (read_energy_mj() - energy_start_mj_) / 1000.0};
  }

  std::string describe() const {
    char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE], driver[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
    unsigned limit_mw = 0;
    NVML_CHECK(nvmlDeviceGetName(device_, name, sizeof name));
    NVML_CHECK(nvmlSystemGetDriverVersion(driver, sizeof driver));
    const bool has_limit = nvml_supported("nvmlDeviceGetEnforcedPowerLimit", nvmlDeviceGetEnforcedPowerLimit(device_, &limit_mw));
    char out[256];
    std::snprintf(out, sizeof out, "\"gpu\": \"%s\", \"driver\": \"%s\", \"power_limit_w\": %s", name, driver,
                  json_number(has_limit ? std::optional<double>(limit_mw / 1000.0) : std::nullopt).c_str());
    return out;
  }

 private:
  double read_energy_mj() const {
    unsigned long long mj = 0;
    NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(device_, &mj));
    return static_cast<double>(mj);
  }

  Sample read(Clock::time_point at) const {
    Sample s{std::chrono::duration<double>(at - t0_).count(), 0, 0, 0, {}};

    nvmlFieldValue_t power{};
    power.fieldId = NVML_FI_DEV_POWER_INSTANT;
    power.scopeId = NVML_POWER_SCOPE_GPU;
    NVML_CHECK(nvmlDeviceGetClockInfo(device_, NVML_CLOCK_SM, &s.sm_mhz));
    NVML_CHECK(nvmlDeviceGetFieldValues(device_, 1, &power));
    NVML_CHECK(power.nvmlReturn);
    nvmlTemperature_t temperature{nvmlTemperature_v1, NVML_TEMPERATURE_GPU, 0};
    NVML_CHECK(nvmlDeviceGetTemperatureV(device_, &temperature));
    nvmlMemory_t memory{};
    if (nvml_supported("nvmlDeviceGetMemoryInfo", nvmlDeviceGetMemoryInfo(device_, &memory))) s.used_mib = unsigned(memory.used >> 20);
    s.celsius = temperature.temperature;
    s.watts = power.value.uiVal / 1000.0;
    return s;
  }

  nvmlDevice_t device_{};
  std::chrono::duration<double> period_;
  Clock::time_point t0_;
  double energy_start_mj_ = 0;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::vector<Sample> samples_;
};

double trapezoid(const std::vector<Sample>& samples) {
  double sum = 0;
  for (size_t i = 1; i < samples.size(); ++i)
    sum += 0.5 * (samples[i - 1].watts + samples[i].watts) * (samples[i].seconds - samples[i - 1].seconds);
  return sum;
}

void run_load(double seconds) {
  constexpr std::size_t k_load_bytes = std::size_t{1} << 30;
  tela::Arena buffer;
  buffer.resize(k_load_bytes);
  for (auto end = Clock::now() + std::chrono::duration<double>(seconds); Clock::now() < end;) {
    for (int i = 0; i < 64; ++i) CUDA_CHECK(cudaMemsetAsync(buffer.at(0), i, k_load_bytes));
    CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: benchmark timing barrier
  }
}

void print_load(const Sampler& sampler, const Trace& trace) {
  const Stats stats = stats_of(trace);
  const double seconds = trace.samples.back().seconds;
  std::printf("{%s, \"seconds\": %.3f, \"joules\": %.3f, \"trapezoid_joules\": %.3f, \"mean_watts\": %.1f, \"max_watts\": %.1f,"
              " \"mean_sm_mhz\": %.0f,\n \"samples\": [",
              sampler.describe().c_str(), seconds, trace.joules, trapezoid(trace.samples), trace.joules / seconds, stats.max_watts,
              stats.mean_mhz);
  for (size_t i = 0; i < trace.samples.size(); ++i) {
    const Sample& s = trace.samples[i];
    std::printf("%s[%.4f, %u, %.3f, %u]", i ? ", " : "", s.seconds, s.sm_mhz, s.watts, s.celsius);
  }
  std::printf("]}\n");
}

void run_renders(const Options& options, Sampler& sampler) {
  std::vector<const char*> pairs;
  for (const std::string& pair : options.engine) pairs.push_back(pair.c_str());
  std::unique_ptr<tela_engine, decltype(&tela_close)> engine(tela_open(pairs.data(), int(pairs.size())), &tela_close);
  if (!engine) throw std::runtime_error(tela_error(nullptr));
  tela_inputs inputs{};
  inputs.request = options.request.c_str();
  tela_outputs out{};
  const auto render = [&] {
    if (tela_render(engine.get(), &inputs, &out)) throw std::runtime_error(tela_error(engine.get()));
  };
  render();
  const double warmup_ms = out.sample_ms;

  std::string renders;
  for (int run = 0; run < options.runs; ++run) {
    sampler.start();
    render();
    const Trace trace = sampler.stop();
    const Stats stats = stats_of(trace);
    const double seconds = trace.samples.back().seconds;
    std::string steps;
    for (int i = 0; i < out.steps; ++i) steps += (i ? ", " : "") + std::to_string(out.step_ms[i]);
    char line[1024];
    std::snprintf(line, sizeof line,
                  "%s\n  {\"wall_s\": %.3f, \"sample_ms\": %.1f, \"encode_ms\": %.1f, \"pack_ms\": %.1f, \"decode_ms\": %.1f, \"step_ms\": [",
                  run ? "," : "", seconds, out.sample_ms, out.encode_ms, out.pack_ms, out.decode_ms);
    renders += line;
    std::snprintf(line, sizeof line,
                  "%s], \"peak_bytes\": %zu, \"peak_mib\": %s, \"joules\": %.1f, \"trapezoid_joules\": %.1f, \"mean_watts\": %.1f,"
                  " \"max_watts\": %.1f, \"mean_sm_mhz\": %.0f, \"min_sm_mhz\": %u, \"max_celsius\": %u}",
                  steps.c_str(), out.peak_bytes, json_number(stats.peak_mib).c_str(), trace.joules, trapezoid(trace.samples),
                  trace.joules / seconds, stats.max_watts, stats.mean_mhz, stats.min_mhz, stats.max_celsius);
    renders += line;
  }
  engine.reset();

  std::string given;
  for (const std::string& pair : options.engine) given += (given.empty() ? "\"" : ", \"") + pair + "\"";
  const std::string precision = tela::gpu::name(tela::gpu::pick(tela::gpu::read(0), {}).precision);
  std::printf("{%s, \"build\": \"%s\", \"precision\": \"%s\", \"request\": \"%s\", \"options\": [%s], \"warmup_sample_ms\": %.1f,\n \"renders\": [%s\n ]}\n",
              sampler.describe().c_str(), options.build.c_str(), precision.c_str(), options.request.c_str(), given.c_str(), warmup_ms,
              renders.c_str());
}

Options parse(int argc, char** argv) {
  const char* usage = "usage: tela-bench --coverage | --load <seconds> [--hz <n>] | --request r.safetensors [--runs n] [--build hash] [--option key=value ...]";
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--coverage") options.is_coverage = true;
    else if (arg == "--load" && i + 1 < argc) options.load_seconds = std::atof(argv[++i]);
    else if (arg == "--hz" && i + 1 < argc) options.sample_hz = std::atoi(argv[++i]);
    else if (arg == "--request" && i + 1 < argc) options.request = argv[++i];
    else if (arg == "--runs" && i + 1 < argc) options.runs = std::atoi(argv[++i]);
    else if (arg == "--build" && i + 1 < argc) options.build = argv[++i];
    else if (arg == "--option" && i + 1 < argc) options.engine.push_back(argv[++i]);
    else throw std::runtime_error(usage);
  }
  if (options.sample_hz < 1) throw std::runtime_error("--hz must be at least 1");
  if (options.runs < 1) throw std::runtime_error("--runs must be at least 1");
  return options;
}

}

int main(int argc, char** argv) {
  try {
    const Options options = parse(argc, argv);
    if (options.is_coverage) {
      for (std::string_view path : vendored) std::printf("%.*s\n", static_cast<int>(path.size()), path.data());
      std::fprintf(stderr, "vendored files: %zu\n", vendored.size());
      return 0;
    }
    if (options.load_seconds <= 0 && options.request.empty()) throw std::runtime_error("nothing to do: give --coverage, --load <seconds> or --request <file>");
    Sampler sampler(options.sample_hz);
    if (!options.request.empty()) return run_renders(options, sampler), 0;
    sampler.start();
    run_load(options.load_seconds);
    print_load(sampler, sampler.stop());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela-bench: %s\n", error.what());
    return 1;
  }
}
