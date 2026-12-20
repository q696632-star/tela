#pragma once

#include "core/parse.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::cli::auth {

inline constexpr std::size_t k_max_key_bytes = 64u << 10;

inline bool has_crlf(std::string_view value) noexcept {
  return value.find_first_of("\r\n") != std::string_view::npos;
}

inline bool keys_match(std::string_view presented, std::string_view expected) noexcept {
  volatile unsigned char diff = (presented.size() == expected.size()) ? 0 : 1;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const unsigned char e = static_cast<unsigned char>(expected[i]);
    const unsigned char p = i < presented.size() ? static_cast<unsigned char>(presented[i]) : e;
    diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(p ^ e));
  }
  return diff == 0;
}

inline std::string_view presented_key(std::string_view x_api_key, std::string_view authorization) noexcept {
  const std::string_view direct = parse::trim(x_api_key);
  if (!direct.empty()) return direct;

  const std::string_view auth = parse::trim(authorization);
  static constexpr std::string_view k_scheme = "bearer";
  if (auth.size() <= k_scheme.size()) return {};
  for (std::size_t i = 0; i < k_scheme.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(auth[i]);
    const char lower = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : static_cast<char>(ch);
    if (lower != k_scheme[i]) return {};
  }
  const std::string_view rest = auth.substr(k_scheme.size());
  if (rest.empty() || (rest.front() != ' ' && rest.front() != '\t')) return {};
  return parse::trim(rest);
}

inline bool route_needs_key(std::string_view path) noexcept {
  return path.starts_with("/v1/") || path == "/free" || path == "/render";
}

inline bool is_loopback_host(std::string_view host) noexcept {
  const std::string_view trimmed = parse::trim(host);
  if (trimmed.empty()) return false;
  if (trimmed == "::1" || trimmed == "[::1]") return true;
  if (trimmed.size() == 9) {
    static constexpr std::string_view k_localhost = "localhost";
    bool match = true;
    for (std::size_t i = 0; i < 9; ++i) {
      const unsigned char ch = static_cast<unsigned char>(trimmed[i]);
      const char lower = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : static_cast<char>(ch);
      if (lower != k_localhost[i]) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  if (!trimmed.starts_with("127.")) return false;
  int octets = 0;
  std::size_t pos = 0;
  while (pos < trimmed.size()) {
    if (octets >= 4) return false;
    std::size_t end = trimmed.find('.', pos);
    if (end == std::string_view::npos) end = trimmed.size();
    const std::string_view part = trimmed.substr(pos, end - pos);
    if (part.empty() || part.size() > 3) return false;
    int val = 0;
    for (char c : part) {
      if (c < '0' || c > '9') return false;
      val = val * 10 + (c - '0');
    }
    if (val > 255) return false;
    ++octets;
    if (end == trimmed.size()) break;
    pos = end + 1;
    if (pos == trimmed.size()) return false;
  }
  return octets == 4;
}

inline std::string read_key_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec) && !ec)
    throw std::runtime_error("cannot read --api-key-file: " + path.string() + " is a directory");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read --api-key-file: " + path.string());
  std::string raw(k_max_key_bytes + 1, '\0');
  in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
  if (in.bad()) throw std::runtime_error("cannot read --api-key-file: " + path.string());
  const auto got = static_cast<std::size_t>(in.gcount());
  if (got > k_max_key_bytes)
    throw std::runtime_error("--api-key-file exceeds 64 KiB limit: " + path.string());
  raw.resize(got);
  return raw;
}

inline std::string resolve_key(bool has_inline, std::string_view inline_key, bool has_file, std::string_view file_path,
                               std::string_view env_key) {
  if (has_inline && has_file)
    throw std::runtime_error("pass --api-key or --api-key-file, not both");
  if (has_inline) {
    if (has_crlf(inline_key))
      throw std::runtime_error("--api-key must not contain CR or LF");
    std::string key(parse::trim(inline_key));
    if (key.empty()) throw std::runtime_error("--api-key must not be empty");
    return key;
  }
  if (has_file) {
    if (file_path.empty()) throw std::runtime_error("--api-key-file path must not be empty");
    std::string key(parse::trim(read_key_file(parse::path_from_utf8(file_path))));
    if (key.empty()) throw std::runtime_error("--api-key-file is empty");
    if (has_crlf(key)) throw std::runtime_error("--api-key-file must not contain a newline");
    return key;
  }
  std::string key(parse::trim(env_key));
  if (has_crlf(key)) throw std::runtime_error("TELA_API_KEY must not contain a newline");
  return key;
}

}
