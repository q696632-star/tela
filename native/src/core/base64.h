#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::base64 {

namespace detail {

inline constexpr std::array<std::int8_t, 256> k_decode_lut = [] {
  std::array<std::int8_t, 256> t{};
  t.fill(-1);
  for (int i = 0; i < 26; ++i) {
    t[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
    t[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
  }
  for (int i = 0; i < 10; ++i) {
    t[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
  }
  t[static_cast<std::size_t>('+')] = 62;
  t[static_cast<std::size_t>('/')] = 63;
  return t;
}();

template <class Out>
void decode_into(std::string_view input, Out& out) {
  using Elem = typename Out::value_type;
  out.reserve((input.size() / 4u) * 3u + 3u);
  std::uint32_t acc = 0;
  int bits = 0;
  std::size_t data_chars = 0;
  std::size_t pad_chars = 0;

  for (char ch : input) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
    if (ch == '=') {
      ++pad_chars;
      if (pad_chars > 2u) throw std::runtime_error("invalid base64 padding");
      continue;
    }
    if (pad_chars > 0u) throw std::runtime_error("invalid base64 padding");
    const std::int8_t v = k_decode_lut[static_cast<unsigned char>(ch)];
    if (v < 0) throw std::runtime_error("invalid base64 character");
    acc = (acc << 6) | static_cast<std::uint32_t>(v);
    bits += 6;
    ++data_chars;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<Elem>((acc >> bits) & 0xFFu));
    }
  }

  const std::size_t rem = data_chars & 3u;
  if (rem == 1u) throw std::runtime_error("truncated base64 input");
  if (rem == 0u) {
    if (pad_chars != 0u) throw std::runtime_error("invalid base64 padding");
  } else if (rem == 2u) {
    if (pad_chars != 2u) throw std::runtime_error("invalid base64 padding");
    if ((acc & 0xFu) != 0u) throw std::runtime_error("non-zero base64 padding bits");
  } else {
    if (pad_chars != 1u) throw std::runtime_error("invalid base64 padding");
    if ((acc & 0x3u) != 0u) throw std::runtime_error("non-zero base64 padding bits");
  }
}

}  // namespace detail

inline std::string encode(const void* data, std::size_t bytes) {
  if (bytes > 0u && data == nullptr) {
    throw std::runtime_error("base64::encode: null input with non-zero length");
  }
  static constexpr char k_tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* src = static_cast<const std::uint8_t*>(data);
  std::string out;
  out.reserve(((bytes + 2u) / 3u) * 4u);
  for (std::size_t i = 0; i < bytes; i += 3u) {
    const std::uint32_t b0 = src[i];
    const std::uint32_t b1 = (i + 1u < bytes) ? src[i + 1u] : 0u;
    const std::uint32_t b2 = (i + 2u < bytes) ? src[i + 2u] : 0u;
    const std::uint32_t n = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(k_tbl[(n >> 18) & 63u]);
    out.push_back(k_tbl[(n >> 12) & 63u]);
    out.push_back(i + 1u < bytes ? k_tbl[(n >> 6) & 63u] : '=');
    out.push_back(i + 2u < bytes ? k_tbl[n & 63u] : '=');
  }
  return out;
}

inline std::string encode(std::string_view input) { return encode(input.data(), input.size()); }

inline std::string encode(std::span<const std::uint8_t> input) { return encode(input.data(), input.size()); }

inline std::vector<std::uint8_t> decode(std::string_view input) {
  std::vector<std::uint8_t> out;
  detail::decode_into(input, out);
  return out;
}

inline std::string decode_string(std::string_view input) {
  std::string out;
  detail::decode_into(input, out);
  return out;
}

}  // namespace tela::base64
