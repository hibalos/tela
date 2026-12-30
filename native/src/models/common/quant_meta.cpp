#include "models/common/quant_meta.h"

#include "core/json.h"
#include "core/math.h"
#include "core/parse.h"

#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tela::quant {
namespace {

constexpr std::string_view k_model_diff_prefix = "model.diffusion_model.";
constexpr std::string_view k_diff_prefix = "diffusion_model.";

struct QuantLayerJson {
  nlohmann::json json;
  std::string source;
};

std::string_view strip_diffusion_root(std::string_view prefix) noexcept {
  if (prefix.starts_with(k_model_diff_prefix)) return prefix.substr(k_model_diff_prefix.size());
  if (prefix.starts_with(k_diff_prefix)) return prefix.substr(k_diff_prefix.size());
  return prefix;
}

const nlohmann::json* read_quant_metadata_layers(const Safetensors& st) {
  constexpr std::size_t k_max_quant_metadata_bytes = std::size_t(16) << 20;
  const auto it = st.metadata().find("_quantization_metadata");
  if (it == st.metadata().end()) return nullptr;
  const std::string path_str = parse::utf8_from_path(st.path());
  if (it->second.size() > k_max_quant_metadata_bytes) {
    throw std::runtime_error(path_str + ": _quantization_metadata exceeds 16 MiB limit");
  }

  struct QuantMetaCache {
    bool valid = false;
    std::string raw;
    nlohmann::json layers;
  };
  thread_local QuantMetaCache cache;
  if (!cache.valid || cache.raw != it->second) {
    nlohmann::json root;
    try {
      root = parse::json_checked(it->second, k_max_quant_metadata_bytes);
    } catch (const parse::ValidationError&) {
      throw std::runtime_error(path_str +
                               ": malformed _quantization_metadata (expected JSON object with object 'layers')");
    }
    if (!root.is_object() || !root.contains("layers") || !root["layers"].is_object()) {
      throw std::runtime_error(path_str +
                               ": malformed _quantization_metadata (expected JSON object with object 'layers')");
    }
    cache.layers = std::move(root["layers"]);
    cache.raw = it->second;
    cache.valid = true;
  }
  return &cache.layers;
}

std::optional<QuantLayerJson> find_quant_metadata_layer(const Safetensors& st, std::string_view prefix) {
  const nlohmann::json* layers = read_quant_metadata_layers(st);
  if (!layers) return std::nullopt;
  const std::string_view bare = strip_diffusion_root(prefix);
  const std::array<std::string, 4> candidates{
      std::string(prefix),
      std::string(bare),
      std::string(k_model_diff_prefix) + std::string(bare),
      std::string(k_diff_prefix) + std::string(bare),
  };
  for (const std::string& cand : candidates) {
    const auto lit = layers->find(cand);
    if (lit == layers->end()) continue;
    if (!lit->is_object()) {
      throw std::runtime_error(parse::utf8_from_path(st.path()) + ": _quantization_metadata.layers['" + cand +
                               "'] must be a JSON object");
    }
    return QuantLayerJson{*lit, "_quantization_metadata.layers['" + cand + "']"};
  }
  return std::nullopt;
}

std::optional<QuantLayerJson> read_comfy_quant_json(const Safetensors& st, std::string_view prefix) {
  constexpr std::size_t k_max_comfy_quant_bytes = 4096;
  const std::string key = std::string(prefix) + ".comfy_quant";
  if (st.has(key)) {
    const std::string path_str = parse::utf8_from_path(st.path());
    const TensorView& cq = st.at(key);
    if (cq.dtype != Dtype::u8 || cq.shape.size() != 1 || cq.bytes == 0 || cq.bytes > k_max_comfy_quant_bytes) {
      throw std::runtime_error(path_str + ": " + key + " must be 1D U8 with 1..4096 bytes");
    }
    std::string raw(cq.bytes, '\0');
    const ByteSource src = st.slice(cq);
    if (src.file) src.file->read_cached(src.offset_bytes, raw.data(), src.bytes);
    else std::memcpy(raw.data(), src.ptr(), src.bytes);

    nlohmann::json parsed;
    try {
      parsed = parse::json_checked(raw, k_max_comfy_quant_bytes);
    } catch (const parse::ValidationError&) {
      throw std::runtime_error(path_str + ": " + key + " is not a valid JSON object");
    }
    if (!parsed.is_object()) {
      throw std::runtime_error(path_str + ": " + key + " is not a valid JSON object");
    }
    return QuantLayerJson{std::move(parsed), key};
  }
  return find_quant_metadata_layer(st, prefix);
}

int parse_positive_int(const nlohmann::json& node, const std::string& path_str, const std::string& source,
                       std::string_view field) {
  if (!node.is_number_integer() || node.is_boolean()) {
    throw std::runtime_error(path_str + ": " + source + " requires integer '" + std::string(field) + "'");
  }
  if (node.is_number_unsigned()) {
    const std::uint64_t val = node.get<std::uint64_t>();
    if (val == 0 || val > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(path_str + ": " + source + " has out-of-range " + std::string(field) + "=" +
                               std::to_string(val));
    }
    return static_cast<int>(val);
  }
  const std::int64_t val = node.get<std::int64_t>();
  if (val <= 0 || val > std::numeric_limits<int>::max()) {
    throw std::runtime_error(path_str + ": " + source + " has invalid " + std::string(field) + "=" +
                             std::to_string(val));
  }
  return static_cast<int>(val);
}

}  // namespace

bool is_power_of_four(std::int64_t value) noexcept {
  return value >= 4 && (value & (value - 1)) == 0 && (value & 0x5555555555555555LL) != 0;
}

std::array<std::string_view, 3> safetensors_prefixes() noexcept {
  return {"", k_model_diff_prefix, k_diff_prefix};
}

bool has_comfy_quant(const Safetensors& st, std::string_view prefix) {
  if (st.has(std::string(prefix) + ".comfy_quant")) return true;
  return find_quant_metadata_layer(st, prefix).has_value();
}

std::optional<ComfyQuantSpec> parse_comfy_quant(const Safetensors& st, std::string_view prefix) {
  const auto layer = read_comfy_quant_json(st, prefix);
  if (!layer) return std::nullopt;
  const std::string path_str = parse::utf8_from_path(st.path());
  const nlohmann::json& j = layer->json;

  ComfyQuantSpec out;
  out.source = layer->source;
  if (j.contains("format")) {
    if (!j["format"].is_string()) {
      throw std::runtime_error(path_str + ": " + out.source + " requires string 'format'");
    }
    out.format = j["format"].get<std::string>();
  }
  if (j.contains("convrot")) {
    if (!j["convrot"].is_boolean()) {
      throw std::runtime_error(path_str + ": " + out.source + " requires boolean 'convrot'");
    }
    out.convrot = j["convrot"].get<bool>();
  }
  if (j.contains("convrot_groupsize")) {
    const auto& gs_node = j["convrot_groupsize"];
    if (gs_node.is_null()) {
      if (out.convrot.value_or(false)) {
        throw std::runtime_error(path_str + ": " + out.source + " requires integer 'convrot_groupsize'");
      }
    } else {
      const int gs = parse_positive_int(gs_node, path_str, out.source, "convrot_groupsize");
      if (!is_power_of_four(gs)) {
        throw std::runtime_error(path_str + ": " + out.source + " has unsupported convrot_groupsize=" +
                                 std::to_string(gs) + " (must be a power of 4 >= 4)");
      }
      out.convrot_groupsize = gs;
    }
  }
  if (j.contains("group_size")) {
    const int gs = parse_positive_int(j["group_size"], path_str, out.source, "group_size");
    if (!tela::is_pow2(static_cast<std::size_t>(gs))) {
      throw std::runtime_error(path_str + ": " + out.source + " has unsupported group_size=" + std::to_string(gs) +
                               " (must be a positive power of 2)");
    }
    out.group_size = gs;
  }
  return out;
}

int require_convrot_groupsize(const Safetensors& st, std::string_view prefix, int cols,
                              std::string_view expected_format) {
  if (cols <= 0) {
    throw std::runtime_error(std::string(prefix) + ": ConvRot requires cols > 0 (got " + std::to_string(cols) + ")");
  }
  const auto spec = parse_comfy_quant(st, prefix);
  const std::string path_str = parse::utf8_from_path(st.path());
  if (!spec) {
    throw std::runtime_error(path_str + ": missing " + std::string(prefix) + ".comfy_quant");
  }
  if (!expected_format.empty()) {
    if (spec->format.empty()) {
      throw std::runtime_error(path_str + ": " + spec->source + " missing string 'format'");
    }
    if (spec->format != expected_format) {
      throw std::runtime_error(path_str + ": " + spec->source + " has unsupported format '" + spec->format +
                               "' (expected '" + std::string(expected_format) + "')");
    }
  }
  if (!spec->convrot.value_or(false)) return 0;
  if (spec->convrot_groupsize <= 0) {
    throw std::runtime_error(path_str + ": " + spec->source + " requires integer 'convrot_groupsize'");
  }
  if (spec->convrot_groupsize > cols || !is_power_of_four(spec->convrot_groupsize) ||
      (cols % spec->convrot_groupsize) != 0) {
    throw std::runtime_error(path_str + ": " + spec->source + " has unsupported convrot_groupsize=" +
                             std::to_string(spec->convrot_groupsize) + " for cols=" + std::to_string(cols) +
                             " (must be a power of 4 >= 4 dividing cols)");
  }
  return spec->convrot_groupsize;
}

void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols, std::string_view expected_format) {
  constexpr int k_convrot_group_size = 256;
  if (cols <= 0 || (cols % k_convrot_group_size) != 0) {
    throw std::runtime_error(std::string(prefix) + ": ConvRot requires cols > 0 and divisible by 256 (got " +
                             std::to_string(cols) + ")");
  }
  const int group_size = require_convrot_groupsize(st, prefix, cols, expected_format);
  const std::string path_str = parse::utf8_from_path(st.path());
  if (group_size == 0) {
    throw std::runtime_error(path_str + ": " + std::string(prefix) + ".comfy_quant requires convrot=true");
  }
  if (group_size != k_convrot_group_size) {
    throw std::runtime_error(path_str + ": " + std::string(prefix) + ".comfy_quant requires convrot_groupsize=256");
  }
}

}  // namespace tela::quant
