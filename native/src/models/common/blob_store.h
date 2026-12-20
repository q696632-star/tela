#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela {

class BlobStore {
 public:
  static constexpr std::size_t k_default_cap_bytes = std::size_t(1) << 30;
  BlobStore() = default;
  BlobStore(std::filesystem::path dir, std::uint32_t format_version,
            std::size_t cap_bytes = k_default_cap_bytes) noexcept
      : dir_(std::move(dir)), format_version_(format_version), cap_bytes_(cap_bytes) {}
  BlobStore(const BlobStore&) = delete;
  BlobStore& operator=(const BlobStore&) = delete;
  bool enabled() const noexcept { return !dir_.empty(); }
  std::filesystem::path entry_path(std::string_view key_hex) const { return dir_ / (std::string(key_hex) + ".blob"); }
  bool load(std::string_view key_hex, std::vector<std::byte>& out) const noexcept;
  void store(std::string_view key_hex, std::span<const std::byte> payload) const noexcept;

 private:
  void sweep_once() const noexcept;
  void evict_over_cap(const std::filesystem::path& keep) const noexcept;
  std::filesystem::path dir_;
  std::uint32_t format_version_ = 0;
  std::size_t cap_bytes_ = k_default_cap_bytes;
  mutable std::atomic<bool> swept_{false};
  mutable std::atomic<bool> skip_logged_{false};
};

}
