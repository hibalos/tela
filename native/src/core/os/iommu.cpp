#include "core/os.h"
#include "core/parse.h"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace tela::os::detail {
namespace {

namespace fs = std::filesystem;

std::optional<std::uint32_t> read_sysfs_hex_u32(const fs::path& path) noexcept {
  try {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line)) return std::nullopt;
    std::string_view sv = parse::trim(line);
    if (sv.size() < 3 || sv[0] != '0' || (sv[1] != 'x' && sv[1] != 'X')) return std::nullopt;
    sv.remove_prefix(2);
    std::uint32_t val = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val, 16);
    return (ec == std::errc{} && ptr == sv.data() + sv.size()) ? std::optional<std::uint32_t>(val) : std::nullopt;
  } catch (...) { return std::nullopt; }
}

}  // namespace

bool is_translating_iommu_type(std::string_view type) noexcept {
  const std::string_view trimmed = parse::trim(type);
  return trimmed == "DMA" || trimmed == "DMA-FQ";
}

bool sysfs_gpu_iommu_is_translating(const fs::path& sysfs_pci_root) noexcept {
  try {
    std::error_code ec;
    if (!fs::is_directory(sysfs_pci_root, ec) || ec) return false;
    for (fs::directory_iterator it(sysfs_pci_root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
      const fs::path& dev = it->path();
      if (read_sysfs_hex_u32(dev / "vendor") != 0x10deu) continue;
      const auto cls = read_sysfs_hex_u32(dev / "class");
      if (!cls || (*cls >> 16) != 0x03u) continue;
      std::ifstream type_in(dev / "iommu_group" / "type");
      std::string iommu_type;
      if (std::getline(type_in, iommu_type) && is_translating_iommu_type(iommu_type)) return true;
    }
  } catch (...) {}
  return false;
}

}  // namespace tela::os::detail
