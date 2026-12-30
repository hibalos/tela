#include "lora/types.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace tela::lora {

namespace detail {

std::optional<double> metadata_alpha(const Safetensors& map, const std::filesystem::path& path) {
  const auto it = map.metadata().find("lora_alpha");
  if (it == map.metadata().end() || it->second.empty()) return std::nullopt;
  try {
    std::size_t end = 0;
    const double v = std::stod(it->second, &end);
    if (end != it->second.size() || !std::isfinite(v)) throw std::invalid_argument("invalid");
    return v;
  } catch (const std::exception&) {
    throw std::runtime_error(path.string() + ": invalid __metadata__.lora_alpha '" + it->second + "'");
  }
}

double read_alpha_checked(const Safetensors& map, const std::filesystem::path& path, std::string_view name) {
  const double v = read_scalar_f64(map, name);
  if (!std::isfinite(v))
    throw std::runtime_error(path.string() + ": non-finite LoRA alpha in '" + std::string(name) + "'");
  return v;
}

}  // namespace detail

std::string_view strip_prefixes(std::string_view sv) noexcept {
  static constexpr std::string_view k_prefixes[] = {
      "base_model.", "model.", "diffusion_model.", "transformer.", "unet.",
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::string_view pfx : k_prefixes) {
      if (sv.starts_with(pfx)) {
        sv.remove_prefix(pfx.size());
        changed = true;
      }
    }
  }
  return sv;
}

int infer_block_index(const Linear& lin) noexcept {
  if (lin.block >= 0) return lin.block;
  if (lin.step_invariant || lin.branch == BranchKind::shadow_fold) return -1;
  const std::string_view stripped = strip_prefixes(lin.key);
  const std::size_t dot = stripped.find('.');
  if (dot == std::string_view::npos) return -1;
  const std::string_view head = stripped.substr(0, dot);
  const bool is_block_group =
      head == "blocks" || head == "layers" || head.ends_with("_blocks") || head.ends_with("_layers");
  if (!is_block_group) return -1;
  const std::string_view rest = stripped.substr(dot + 1);
  std::size_t digits = 0;
  while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') ++digits;
  if (digits == 0 || digits >= rest.size() || rest[digits] != '.') return -1;
  int idx = -1;
  const auto [ptr, ec] = std::from_chars(rest.data(), rest.data() + digits, idx);
  if (ec == std::errc{} && ptr == rest.data() + digits && idx >= 0) return idx;
  return -1;
}

std::string format_blocks(const BlockMask& mask) {
  if (!mask.active) return {};
  std::string out;
  int idx = 0;
  while (idx < BlockMask::k_max_blocks) {
    if (!mask.contains(idx)) {
      ++idx;
      continue;
    }
    const int start = idx;
    while (idx + 1 < BlockMask::k_max_blocks && mask.contains(idx + 1)) ++idx;
    if (!out.empty()) out.push_back(',');
    out += std::to_string(start);
    if (idx > start) {
      out += "..";
      out += std::to_string(idx);
    }
    ++idx;
  }
  return out;
}

std::optional<ParsedKey> parse_adapter_key(std::string_view name) noexcept {
  struct SuffixRule {
    std::string_view suffix;
    KeyRole role;
  };
  static constexpr SuffixRule k_suffixes[] = {
      {".lora_linear_layer.down.weight", KeyRole::lora_down},
      {".lora_linear_layer.up.weight", KeyRole::lora_up},
      {".lora_down.weight", KeyRole::lora_down},
      {".lora_up.weight", KeyRole::lora_up},
      {".lora_mid.weight", KeyRole::lora_mid},
      {".lora_A.weight", KeyRole::lora_down},
      {".lora_B.weight", KeyRole::lora_up},
      {".lora_a.weight", KeyRole::lora_down},
      {".lora_b.weight", KeyRole::lora_up},
      {".lora.down.weight", KeyRole::lora_down},
      {".lora.up.weight", KeyRole::lora_up},
      {"_lora.down.weight", KeyRole::lora_down},
      {"_lora.up.weight", KeyRole::lora_up},
      {".lora_A", KeyRole::lora_down},
      {".lora_B", KeyRole::lora_up},
      {".lora_a", KeyRole::lora_down},
      {".lora_b", KeyRole::lora_up},
      {".lokr_w1_a", KeyRole::lokr_w1_a},
      {".lokr_w1_b", KeyRole::lokr_w1_b},
      {".lokr_w2_a", KeyRole::lokr_w2_a},
      {".lokr_w2_b", KeyRole::lokr_w2_b},
      {".lokr_t2", KeyRole::lokr_t2},
      {".lokr_w1", KeyRole::lokr_w1},
      {".lokr_w2", KeyRole::lokr_w2},
      {".hada_w1_a", KeyRole::hada_w1_a},
      {".hada_w1_b", KeyRole::hada_w1_b},
      {".hada_w2_a", KeyRole::hada_w2_a},
      {".hada_w2_b", KeyRole::hada_w2_b},
      {".hada_t1", KeyRole::hada_t1},
      {".hada_t2", KeyRole::hada_t2},
      {".diff_b", KeyRole::diff_b},
      {".diff", KeyRole::diff},
      {".dora_scale", KeyRole::dora_scale},
      {".alpha", KeyRole::alpha},
  };
  for (const SuffixRule& r : k_suffixes) {
    if (name.ends_with(r.suffix) && name.size() > r.suffix.size())
      return ParsedKey{name.substr(0, name.size() - r.suffix.size()), {}, r.role};
  }
  constexpr std::string_view k_w = ".weight";
  if (name.ends_with(k_w)) {
    const std::string_view no_w = name.substr(0, name.size() - k_w.size());
    static constexpr SuffixRule k_infixes[] = {
        {".lora_A.", KeyRole::lora_down},
        {".lora_B.", KeyRole::lora_up},
        {".lora_a.", KeyRole::lora_down},
        {".lora_b.", KeyRole::lora_up},
        {".lora_down.", KeyRole::lora_down},
        {".lora_up.", KeyRole::lora_up},
        {".lora_mid.", KeyRole::lora_mid},
    };
    for (const SuffixRule& r : k_infixes) {
      const std::size_t pos = no_w.rfind(r.suffix);
      if (pos == std::string_view::npos || pos == 0) continue;
      const std::string_view adapter = no_w.substr(pos + r.suffix.size());
      if (!adapter.empty() && adapter.find('.') == std::string_view::npos)
        return ParsedKey{no_w.substr(0, pos), adapter, r.role};
    }
  }
  return std::nullopt;
}

float resolve_scale(const Safetensors& map, const std::filesystem::path& path, std::string_view stem,
                    std::string_view adapter_name, int rank, float strength) {
  if (rank <= 0) throw std::runtime_error(path.string() + ": LoRA rank must be positive for '" + std::string(stem) + "'");
  if (!std::isfinite(strength)) throw std::runtime_error(path.string() + ": non-finite LoRA strength");
  double alpha = double(rank);
  const std::string peft_alpha =
      adapter_name.empty() ? std::string{} : (std::string(stem) + "." + std::string(adapter_name) + ".alpha");
  const std::string plain_alpha = std::string(stem) + ".alpha";
  if (!peft_alpha.empty() && map.has(peft_alpha)) alpha = detail::read_alpha_checked(map, path, peft_alpha);
  else if (map.has(plain_alpha)) alpha = detail::read_alpha_checked(map, path, plain_alpha);
  else if (const auto meta = detail::metadata_alpha(map, path)) alpha = *meta;
  return float(double(strength) * (alpha / double(rank)));
}

}  // namespace tela::lora
