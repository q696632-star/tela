#pragma once

#include "core/parse.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::dial {

struct Schema {
  int hidden = 0;
  std::string_view model_family;
  std::span<const std::string_view> shift_names, bias_names;
};

struct Spec {
  std::filesystem::path path;
  double strength = 1.0;
  bool hold = false, clear = false;
  bool operator==(const Spec&) const = default;
};

struct Data { std::vector<float> shift, condition_bias; };
struct Result { std::vector<float> shift, condition_bias; std::string bias_key; };

Spec parse_spec(std::string_view raw, std::string_view key = "dial");
std::filesystem::path resolve_path(const std::filesystem::path& spec, std::span<const parse::ModelRoot> roots,
                                   bool emit_log = true);
Data load(const std::filesystem::path& path, const Schema& schema);
Result build(std::span<const Spec> specs, std::span<const parse::ModelRoot> roots, const Schema& schema,
             bool emit_log = true);

}
