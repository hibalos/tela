#include "models/h3/refmod.h"

#include "core/parse.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace tela::refmod {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("refmod: " + msg); }

constexpr std::array<std::pair<std::string_view, float>, 4> k_retention_presets = {{
    {"fully_preserved", 1.0f},
    {"partially_preserved", 0.7f},
    {"attribute_transfer", 0.4f},
    {"weak_reference", 0.15f},
}};

constexpr std::array<std::pair<std::string_view, CurveDirection>, 5> k_directions = {{
    {"constant", CurveDirection::constant},
    {"concept_at_start", CurveDirection::concept_at_start},
    {"concept_at_middle", CurveDirection::concept_at_middle},
    {"concept_at_end", CurveDirection::concept_at_end},
    {"concept_at_ends", CurveDirection::concept_at_ends},
}};

constexpr std::array<std::pair<std::string_view, CurveShape>, 11> k_shapes = {{
    {"linear", CurveShape::linear},
    {"ease", CurveShape::ease},
    {"sigmoid", CurveShape::sigmoid},
    {"tanh", CurveShape::tanh},
    {"quadratic", CurveShape::quadratic},
    {"cubic", CurveShape::cubic},
    {"exponential", CurveShape::exponential},
    {"stair", CurveShape::stair},
    {"elastic", CurveShape::elastic},
    {"bump", CurveShape::bump},
    {"dip", CurveShape::dip},
}};

std::string normalize_mode(std::string_view mode) {
  if (mode == "full" || mode == "Full Reference") return "encode";
  if (mode == "pooled" || mode == "Compressed Reference") return "training";
  return mode.empty() ? std::string("encode") : std::string(mode);
}

std::size_t expected_floats(Kind kind, int t, int h, int w) {
  if (kind == Kind::audio)
    return std::size_t(model::audio_in) * model::audio_streams * std::size_t(t);
  return std::size_t(model::latent_channels) * std::size_t(t) * std::size_t(h) * std::size_t(w);
}

void validate_item(const Item& item, std::string_view who) {
  if (item.kind == Kind::audio) {
    if (item.t < 1) fail(std::string(who) + ": audio latent_t must be >= 1");
    if (item.latent.size() != expected_floats(item.kind, item.t, 0, 0))
      fail(std::string(who) + ": audio latent float count mismatch");
    return;
  }
  if (item.t < 1 || item.h <= 0 || item.w <= 0)
    fail(std::string(who) + ": visual latent dimensions must be positive");
  if (item.kind == Kind::image && item.t != 1)
    fail(std::string(who) + ": image latent_t must be 1");
  if (item.h % model::patch != 0 || item.w % model::patch != 0)
    fail(std::string(who) + ": visual latent h/w must be even");
  if (item.latent.size() != expected_floats(item.kind, item.t, item.h, item.w))
    fail(std::string(who) + ": visual latent float count mismatch");
}

bool passes_filter(Kind kind, ComponentFilter filter) noexcept {
  if (filter == ComponentFilter::all) return true;
  if (filter == ComponentFilter::audio) return kind == Kind::audio;
  return kind != Kind::audio;
}

double apply_direction(CurveDirection dir, double y) {
  switch (dir) {
    case CurveDirection::constant: return y;
    case CurveDirection::concept_at_end: return y;
    case CurveDirection::concept_at_start: return 1.0 - y;
    case CurveDirection::concept_at_middle: return 1.0 - std::abs(2.0 * y - 1.0);
    case CurveDirection::concept_at_ends: return std::abs(2.0 * y - 1.0);
  }
  return 1.0;
}

std::optional<CurveSpec> parse_curve_json(const Json& entry) {
  if (entry.is_string()) return parse_legacy_curve(entry.get<std::string>());
  if (!entry.is_array() || entry.size() != 3 || !entry[0].is_string() || !entry[1].is_string() || !entry[2].is_number())
    return std::nullopt;
  const auto dir = parse_curve_direction(entry[0].get<std::string>());
  const auto shape = parse_curve_shape(entry[1].get<std::string>());
  if (!dir || !shape) return std::nullopt;
  const float val = entry[2].get<float>();
  if (!std::isfinite(val)) return std::nullopt;
  return CurveSpec{*dir, *shape, std::clamp(val, 0.0f, 1.0f), true};
}

OrderedJson curve_to_json(const CurveSpec& c) {
  return OrderedJson::array({std::string(direction_name(c.direction)), std::string(shape_name(c.shape)), c.value});
}

void parse_config_into(Item& item, const Json& meta) {
  const auto it = meta.find("refmod_config");
  if (it == meta.end()) return;
  Json cfg;
  if (it->is_string()) {
    cfg = Json::parse(it->get<std::string>(), nullptr, false);
  } else if (it->is_object()) {
    cfg = *it;
  }
  if (!cfg.is_object()) return;
  if (const auto r = cfg.find("retention"); r != cfg.end()) {
    if (r->is_number()) {
      const float v = r->get<float>();
      if (std::isfinite(v)) item.retention = std::clamp(v, 0.0f, 1.0f);
    } else if (r->is_string()) {
      if (const auto preset = parse_retention_preset(r->get<std::string>())) item.retention = *preset;
    }
  }
  if (const auto c = cfg.find("curve"); c != cfg.end()) {
    if (const auto parsed = parse_curve_json(*c)) item.frame_curve = *parsed;
  }
  if (const auto sc = cfg.find("step_curve"); sc != cfg.end()) {
    if (const auto parsed = parse_curve_json(*sc)) item.step_curve = *parsed;
  }
}

std::string str_or(const Json& obj, const char* key, std::string_view fallback = {}) {
  const auto it = obj.find(key);
  return (it != obj.end() && it->is_string()) ? it->get<std::string>() : std::string(fallback);
}

int int_or(const Json& obj, const char* key, int fallback) {
  const auto it = obj.find(key);
  return (it != obj.end() && it->is_number_integer()) ? it->get<int>() : fallback;
}

Kind infer_kind(const Json& meta, const TensorView& view) {
  const std::string k = str_or(meta, "kind");
  if (k == "audio") return Kind::audio;
  if (k == "image") return Kind::image;
  if (k == "video") return Kind::video;
  if (view.shape.size() == 4) return Kind::audio;
  if (view.shape.size() == 5) return view.shape[2] == 1 ? Kind::image : Kind::video;
  fail("cannot infer RefMod kind from metadata or tensor shape");
}

Item parse_item(const Json& meta, const Safetensors& st, std::string_view tensor_name,
                std::string_view fallback_name) {
  const TensorView& view = st.at(tensor_name);
  Item item;
  item.kind = infer_kind(meta, view);
  if (item.kind == Kind::audio) {
    if (view.shape.size() != 4 || view.shape[0] != 1 || view.shape[1] != model::audio_in ||
        view.shape[2] != model::audio_streams || view.shape[3] < 1)
      fail(std::string(tensor_name) + ": expected audio tensor [1,32,2,T]");
    item.t = static_cast<int>(view.shape[3]);
    item.h = item.w = 0;
  } else {
    if (view.shape.size() != 5 || view.shape[0] != 1 || view.shape[1] != model::latent_channels ||
        view.shape[2] < 1 || view.shape[3] < 1 || view.shape[4] < 1 ||
        view.shape[3] % model::patch != 0 || view.shape[4] % model::patch != 0)
      fail(std::string(tensor_name) + ": expected visual tensor [1,24,T,H,W] with even H/W");
    if (item.kind == Kind::image && view.shape[2] != 1)
      fail(std::string(tensor_name) + ": image RefMod must have T == 1");
    item.t = static_cast<int>(view.shape[2]);
    item.h = static_cast<int>(view.shape[3]);
    item.w = static_cast<int>(view.shape[4]);
  }
  item.latent = read_as<float>(st, tensor_name);
  item.name = str_or(meta, "name", fallback_name);
  item.mode = normalize_mode(str_or(meta, "mode", "encode"));
  item.source = str_or(meta, "source");
  item.source_shape = str_or(meta, "source_shape");
  item.pool = str_or(meta, "pool");
  item.optimize_steps = int_or(meta, "optimize_steps", 0);
  item.description = str_or(meta, "description");
  item.concept_type = str_or(meta, "concept_type", item.kind == Kind::audio ? "voice" : "generic");
  item.sample_rate = int_or(meta, "sample_rate", k_default_sample_rate);
  if (const auto tags = meta.find("tags"); tags != meta.end() && tags->is_array()) {
    for (const auto& t : *tags)
      if (t.is_string()) item.tags.push_back(t.get<std::string>());
  }
  parse_config_into(item, meta);
  validate_item(item, tensor_name);
  return item;
}

OrderedJson item_metadata_json(const Item& item) {
  OrderedJson meta = OrderedJson::object();
  meta["name"] = item.name;
  meta["kind"] = std::string(kind_name(item.kind));
  meta["latent_h"] = item.h;
  meta["latent_w"] = item.w;
  meta["latent_t"] = item.t;
  meta["mode"] = item.mode.empty() ? std::string("encode") : item.mode;
  meta["source"] = item.source;
  meta["source_shape"] = item.source_shape;
  meta["pool"] = item.pool;
  meta["optimize_steps"] = item.optimize_steps;
  meta["tags"] = item.tags;
  meta["description"] = item.description;
  meta["concept_type"] = item.concept_type.empty() ? std::string("generic") : item.concept_type;
  meta["_format_version"] = 4;
  meta["sample_rate"] = item.sample_rate > 0 ? item.sample_rate : k_default_sample_rate;
  OrderedJson cfg = OrderedJson::object();
  if (item.retention < 0.9999f) cfg["retention"] = item.retention;
  if (item.frame_curve.active) cfg["curve"] = curve_to_json(item.frame_curve);
  if (item.step_curve.active) cfg["step_curve"] = curve_to_json(item.step_curve);
  if (!cfg.empty()) meta["refmod_config"] = cfg.dump();
  return meta;
}

Json read_meta_json(const Safetensors& st, const fs::path& path) {
  const std::string path_u8 = parse::utf8_from_path(path);
  const auto& hdr = st.metadata();
  for (std::string_view key : {k_meta_key, k_audio_meta_key}) {
    if (const auto it = hdr.find(std::string(key)); it != hdr.end()) {
      const Json parsed = Json::parse(it->second, nullptr, false);
      if (!parsed.is_object()) fail(path_u8 + ": malformed JSON in metadata key '" + std::string(key) + "'");
      return parsed;
    }
  }
  fs::path sidecar = path;
  sidecar.replace_extension(".json");
  std::error_code ec;
  if (fs::is_regular_file(sidecar, ec)) {
    std::ifstream in(sidecar);
    if (in) {
      const Json parsed = Json::parse(in, nullptr, false);
      if (parsed.is_object()) return parsed;
    }
  }
  fail(path_u8 + ": missing RefMod metadata (header '" + std::string(k_meta_key) + "' or sidecar .json)");
}

void write_tensor_data(SafetensorsStreamWriter& writer, std::span<const float> src, Dtype dtype) {
  if (dtype == Dtype::f32) {
    writer.write_host(src.data(), src.size() * sizeof(float));
    return;
  }
  if (dtype == Dtype::f16) {
    std::vector<__half> tmp(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = __float2half_rn(src[i]);
    writer.write_host(tmp.data(), tmp.size() * sizeof(__half));
    return;
  }
  if (dtype == Dtype::bf16) {
    std::vector<__nv_bfloat16> tmp(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = __float2bfloat16_rn(src[i]);
    writer.write_host(tmp.data(), tmp.size() * sizeof(__nv_bfloat16));
    return;
  }
  fail("unsupported RefMod save dtype (must be F32, F16, or BF16)");
}

std::size_t dtype_elem_bytes(Dtype dtype) {
  if (dtype == Dtype::f32) return sizeof(float);
  if (dtype == Dtype::f16 || dtype == Dtype::bf16) return 2;
  fail("unsupported RefMod save dtype (must be F32, F16, or BF16)");
}

void upsample_1d_linear(const float* src, int in_n, float* dst, int out_n) {
  if (in_n == 1) {
    std::fill_n(dst, out_n, src[0]);
    return;
  }
  const float scale = float(in_n) / float(out_n);
  for (int i = 0; i < out_n; ++i) {
    const float coord = std::clamp((float(i) + 0.5f) * scale - 0.5f, 0.0f, float(in_n - 1));
    const int i0 = static_cast<int>(std::floor(coord));
    const int i1 = std::min(i0 + 1, in_n - 1);
    const float w = coord - float(i0);
    dst[i] = (1.0f - w) * src[i0] + w * src[i1];
  }
}

void blur_plane_2d(const float* src, float* dst, int h, int w, int sh, int sw,
                   std::vector<float>& pooled, std::vector<float>& row_buf) {
  pooled.resize(std::size_t(sh) * sw);
  for (int oy = 0; oy < sh; ++oy) {
    const int y0 = (oy * h) / sh;
    const int y1 = ((oy + 1) * h + sh - 1) / sh;
    for (int ox = 0; ox < sw; ++ox) {
      const int x0 = (ox * w) / sw;
      const int x1 = ((ox + 1) * w + sw - 1) / sw;
      double sum = 0.0;
      for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) sum += src[std::size_t(y) * w + x];
      pooled[std::size_t(oy) * sw + ox] = float(sum / double((y1 - y0) * (x1 - x0)));
    }
  }
  row_buf.resize(std::size_t(sh) * w);
  for (int oy = 0; oy < sh; ++oy) upsample_1d_linear(pooled.data() + std::size_t(oy) * sw, sw,
                                                     row_buf.data() + std::size_t(oy) * w, w);
  if (sh == 1) {
    for (int y = 0; y < h; ++y) std::copy_n(row_buf.data(), w, dst + std::size_t(y) * w);
    return;
  }
  const float scale_y = float(sh) / float(h);
  for (int y = 0; y < h; ++y) {
    const float cy = std::clamp((float(y) + 0.5f) * scale_y - 0.5f, 0.0f, float(sh - 1));
    const int y0 = static_cast<int>(std::floor(cy));
    const int y1 = std::min(y0 + 1, sh - 1);
    const float wy = cy - float(y0);
    const float* r0 = row_buf.data() + std::size_t(y0) * w;
    const float* r1 = row_buf.data() + std::size_t(y1) * w;
    float* out = dst + std::size_t(y) * w;
    for (int x = 0; x < w; ++x) out[x] = (1.0f - wy) * r0[x] + wy * r1[x];
  }
}

std::string ensure_safetensors_ext(std::string_view name) {
  const std::string low = parse::ascii_lower(name);
  if (low.ends_with(".safetensors")) return std::string(name);
  return std::string(name) + ".safetensors";
}

}

int Item::token_count() const noexcept {
  if (kind == Kind::audio) return model::audio_streams * t;
  return t * (h / model::patch) * (w / model::patch);
}

std::string_view kind_name(Kind kind) noexcept {
  switch (kind) {
    case Kind::image: return "image";
    case Kind::video: return "video";
    case Kind::audio: return "audio";
  }
  return "image";
}

std::string_view direction_name(CurveDirection direction) noexcept {
  for (const auto& [name, val] : k_directions)
    if (val == direction) return name;
  return "constant";
}

std::string_view shape_name(CurveShape shape) noexcept {
  for (const auto& [name, val] : k_shapes)
    if (val == shape) return name;
  return "linear";
}

std::optional<float> parse_retention_preset(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  for (const auto& [name, val] : k_retention_presets)
    if (low == name) return val;
  return std::nullopt;
}

std::optional<CurveDirection> parse_curve_direction(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  if (low == "decrease") return CurveDirection::concept_at_start;
  if (low == "increase") return CurveDirection::concept_at_end;
  for (const auto& [name, val] : k_directions)
    if (low == name) return val;
  return std::nullopt;
}

std::optional<CurveShape> parse_curve_shape(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  for (const auto& [name, val] : k_shapes)
    if (low == name) return val;
  return std::nullopt;
}

std::optional<CurveSpec> parse_legacy_curve(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  if (low == "flat") return CurveSpec{CurveDirection::constant, CurveShape::linear, 1.0f, true};
  if (low == "fade_in") return CurveSpec{CurveDirection::concept_at_end, CurveShape::linear, 1.0f, true};
  if (low == "fade_out") return CurveSpec{CurveDirection::concept_at_start, CurveShape::linear, 1.0f, true};
  if (low == "bump") return CurveSpec{CurveDirection::concept_at_end, CurveShape::bump, 1.0f, true};
  if (low == "dip") return CurveSpec{CurveDirection::constant, CurveShape::dip, 1.0f, true};
  return std::nullopt;
}

double ease(CurveShape shape, double x) {
  switch (shape) {
    case CurveShape::linear: return x;
    case CurveShape::ease: return x * x * (3.0 - 2.0 * x);
    case CurveShape::sigmoid: return 1.0 / (1.0 + std::exp(-12.0 * (x - 0.5)));
    case CurveShape::tanh: return 0.5 * (std::tanh(8.0 * (x - 0.5)) + 1.0);
    case CurveShape::quadratic: return x * x;
    case CurveShape::cubic: return x * x * x;
    case CurveShape::exponential: return std::exp2(x) - 1.0;
    case CurveShape::stair: return std::min(1.0, std::floor(x * 4.0) / 3.0);
    case CurveShape::elastic:
      if (x <= 0.0) return 0.0;
      if (x >= 1.0) return 1.0;
      return std::exp2(-10.0 * x) * std::sin((x * 10.0 - 0.75) * (2.0 * std::numbers::pi / 3.0)) + 1.0;
    case CurveShape::bump: return 1.0 - std::abs(2.0 * x - 1.0);
    case CurveShape::dip: return std::abs(2.0 * x - 1.0);
  }
  return x;
}

float curve_value_at(const CurveSpec& spec, double x) {
  if (!spec.active) return 1.0f;
  const double v = double(spec.value);
  if (spec.direction == CurveDirection::constant) {
    if (spec.shape == CurveShape::linear) return float(std::clamp(v, 0.0, 1.0));
    return float(std::clamp(v * ease(spec.shape, x), 0.0, 1.0));
  }
  const double y = ease(spec.shape, x);
  return float(std::clamp(v * apply_direction(spec.direction, y), 0.0, 1.0));
}

std::vector<float> curve_strengths(const CurveSpec& spec, int t) {
  if (!spec.active || t <= 1) return {};
  if (spec.direction == CurveDirection::constant && spec.shape == CurveShape::linear) {
    if (spec.value >= 1.0f) return {};
    return std::vector<float>(std::size_t(t), std::clamp(spec.value, 0.0f, 1.0f));
  }
  std::vector<float> out(static_cast<std::size_t>(t));
  for (int i = 0; i < t; ++i) out[std::size_t(i)] = curve_value_at(spec, double(i) / double(t - 1));
  return out;
}

std::vector<float> blur_visual(std::span<const float> latent, int t, int h, int w, int factor) {
  const std::size_t total = expected_floats(Kind::video, t, h, w);
  if (latent.size() != total || t < 1 || h < 1 || w < 1 || factor < 1)
    fail("blur_visual: invalid dimensions or latent size");
  const int sh = std::max(1, h / factor);
  const int sw = std::max(1, w / factor);
  std::vector<float> out(total);
  std::vector<float> pooled, row_buf;
  const std::size_t plane = std::size_t(h) * w;
  const std::size_t planes = std::size_t(model::latent_channels) * t;
  for (std::size_t p = 0; p < planes; ++p)
    blur_plane_2d(latent.data() + p * plane, out.data() + p * plane, h, w, sh, sw, pooled, row_buf);
  return out;
}

std::vector<float> blur_audio(std::span<const float> latent, int t, int factor) {
  const std::size_t total = expected_floats(Kind::audio, t, 0, 0);
  if (latent.size() != total || t < 1 || factor < 1)
    fail("blur_audio: invalid dimensions or latent size");
  if (t <= 1) return std::vector<float>(latent.begin(), latent.end());
  const int st = std::max(1, t / factor);
  std::vector<float> out(total);
  std::vector<float> pooled(static_cast<std::size_t>(st));
  const std::size_t rows = std::size_t(model::audio_in) * model::audio_streams;
  for (std::size_t r = 0; r < rows; ++r) {
    const float* src = latent.data() + r * std::size_t(t);
    for (int o = 0; o < st; ++o) {
      const int t0 = (o * t) / st;
      const int t1 = ((o + 1) * t + st - 1) / st;
      double sum = 0.0;
      for (int k = t0; k < t1; ++k) sum += src[k];
      pooled[std::size_t(o)] = float(sum / double(t1 - t0));
    }
    upsample_1d_linear(pooled.data(), st, out.data() + r * std::size_t(t), t);
  }
  return out;
}

std::optional<std::vector<float>> weaken(const Item& item, float strength,
                                         const std::optional<CurveSpec>& curve_override) {
  validate_item(item, item.name.empty() ? "item" : item.name);
  float eff = std::clamp(strength * item.retention, 0.0f, 1.0f);
  if (eff <= 0.0f) return std::nullopt;
  const CurveSpec curve = curve_override ? *curve_override : item.frame_curve;
  if (item.t <= 1 && curve.active && curve.direction != CurveDirection::constant)
    eff = std::min(eff, std::clamp(curve.value, 0.0f, 1.0f));
  if (eff <= 0.0f) return std::nullopt;

  const std::vector<float> frame_w = (item.t > 1 && curve.active) ? curve_strengths(curve, item.t) : std::vector<float>{};
  if (!frame_w.empty()) {
    std::vector<float> weights(frame_w.size());
    bool any_weak = false;
    for (std::size_t i = 0; i < frame_w.size(); ++i) {
      weights[i] = std::clamp(eff * frame_w[i], 0.0f, 1.0f);
      if (weights[i] < 1.0f) any_weak = true;
    }
    if (!any_weak) return item.latent;
    const std::vector<float> blurred = item.kind == Kind::audio
                                           ? blur_audio(item.latent, item.t)
                                           : blur_visual(item.latent, item.t, item.h, item.w);
    std::vector<float> out(item.latent.size());
    if (item.kind == Kind::audio) {
      const std::size_t rows = std::size_t(model::audio_in) * model::audio_streams;
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * std::size_t(item.t);
        for (int k = 0; k < item.t; ++k) {
          const float w = weights[std::size_t(k)];
          out[base + k] = w * item.latent[base + k] + (1.0f - w) * blurred[base + k];
        }
      }
    } else {
      const std::size_t hw = std::size_t(item.h) * item.w;
      for (int c = 0; c < model::latent_channels; ++c) {
        for (int k = 0; k < item.t; ++k) {
          const float w = weights[std::size_t(k)];
          const std::size_t base = (std::size_t(c) * item.t + k) * hw;
          for (std::size_t p = 0; p < hw; ++p)
            out[base + p] = w * item.latent[base + p] + (1.0f - w) * blurred[base + p];
        }
      }
    }
    return out;
  }

  if (eff >= 1.0f) return item.latent;
  const std::vector<float> blurred = item.kind == Kind::audio
                                         ? blur_audio(item.latent, item.t)
                                         : blur_visual(item.latent, item.t, item.h, item.w);
  std::vector<float> out(item.latent.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = eff * item.latent[i] + (1.0f - eff) * blurred[i];
  return out;
}

void apply_mask(Item& item, std::span<const std::uint8_t> rgb_mask, int mask_w, int mask_h, float bg_retention) {
  if (item.kind == Kind::audio) fail("apply_mask: audio RefMod does not accept a spatial mask");
  validate_item(item, "apply_mask");
  if (mask_w <= 0 || mask_h <= 0 || rgb_mask.size() != std::size_t(mask_w) * mask_h * 3)
    fail("apply_mask: invalid RGB mask dimensions");
  const float bg = std::clamp(bg_retention, 0.0f, 1.0f);
  std::vector<float> m_grid(std::size_t(item.h) * item.w);
  for (int oy = 0; oy < item.h; ++oy) {
    const int y0 = (oy * mask_h) / item.h;
    const int y1 = std::max(y0 + 1, ((oy + 1) * mask_h + item.h - 1) / item.h);
    for (int ox = 0; ox < item.w; ++ox) {
      const int x0 = (ox * mask_w) / item.w;
      const int x1 = std::max(x0 + 1, ((ox + 1) * mask_w + item.w - 1) / item.w);
      double sum = 0.0;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          const std::size_t idx = (std::size_t(y) * mask_w + x) * 3;
          sum += (0.299 * rgb_mask[idx] + 0.587 * rgb_mask[idx + 1] + 0.114 * rgb_mask[idx + 2]) / 255.0;
        }
      }
      const float avg = float(sum / double((y1 - y0) * (x1 - x0)));
      m_grid[std::size_t(oy) * item.w + ox] = std::clamp(bg + (1.0f - bg) * avg, 0.0f, 1.0f);
    }
  }
  const std::vector<float> blurred = blur_visual(item.latent, item.t, item.h, item.w);
  const std::size_t hw = std::size_t(item.h) * item.w;
  const std::size_t planes = std::size_t(model::latent_channels) * item.t;
  for (std::size_t pl = 0; pl < planes; ++pl) {
    const std::size_t base = pl * hw;
    for (std::size_t p = 0; p < hw; ++p)
      item.latent[base + p] = m_grid[p] * item.latent[base + p] + (1.0f - m_grid[p]) * blurred[base + p];
  }
}

Spec parse_spec(std::string_view text) {
  if (text.empty()) parse::fail("refmod", text, "is empty");
  const std::size_t base_start = parse::path_modifier_start(text, true);
  std::vector<std::string_view> tail;
  for (std::size_t from = base_start;;) {
    const std::size_t at = text.find(':', from);
    tail.push_back(text.substr(from, at == std::string_view::npos ? at : at - from));
    if (at == std::string_view::npos) break;
    from = at + 1;
  }
  if (tail[0].empty() || tail.size() > 3)
    parse::fail("refmod", text, "wanted <name|path>[:strength[:copies]]");
  Spec spec;
  spec.path = parse::path_from_utf8(text.substr(0, base_start + tail[0].size()));
  if (tail.size() > 1 && !tail[1].empty()) {
    spec.strength = parse::number<float>("refmod", text, tail[1]);
    if (!(spec.strength >= 0.0f && spec.strength <= 1.0f))
      parse::fail("refmod", text, "strength must be in [0, 1]");
  }
  if (tail.size() > 2 && !tail[2].empty()) {
    spec.copies = parse::number<int>("refmod", text, tail[2]);
    if (spec.copies < 1 || spec.copies > k_max_copies)
      parse::fail("refmod", text, "copies must be in 1..10");
  }
  return spec;
}

fs::path resolve_path(std::string_view spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  if (spec.empty()) fail("refmod path is empty");
  if (spec == "." || spec == "..") fail("invalid refmod path '" + std::string(spec) + "'");
  const fs::path p = parse::path_from_utf8(spec);
  if (!parse::is_bare_filename(p)) return parse::resolve_model(p, "refmods", roots, "refmod", true, emit_log);
  return parse::resolve_model(parse::path_from_utf8(ensure_safetensors_ext(spec)), "refmods", roots, "refmod", true,
                              emit_log);
}

fs::path resolve_path(std::string_view spec, const fs::path& explicit_models_dir, bool emit_log) {
  const auto roots = parse::model_search_roots(explicit_models_dir);
  return resolve_path(spec, roots, emit_log);
}

fs::path resolve_save_path(std::string_view out_spec, const fs::path& explicit_models_dir) {
  if (out_spec.empty()) fail("output path or name is empty");
  const fs::path p = parse::path_from_utf8(out_spec);
  const bool drive_rel = (parse::has_drive_prefix(out_spec) &&
                          (out_spec.size() == 2 || (out_spec[2] != '/' && out_spec[2] != '\\'))) ||
                         (p.has_root_name() && !p.is_absolute());
  if (out_spec == "." || out_spec == ".." || drive_rel)
    fail("invalid output path '" + std::string(out_spec) + "'");
  if (parse::is_bare_filename(p)) {
    const fs::path dir = parse::writable_models_dir(explicit_models_dir);
    if (dir.empty()) fail("cannot resolve $TELA_MODELS/refmods/ for bare name '" + std::string(out_spec) + "'");
    return dir / "refmods" / parse::path_from_utf8(ensure_safetensors_ext(out_spec));
  }
  return p.has_extension() ? p : parse::path_from_utf8(ensure_safetensors_ext(out_spec));
}

std::vector<Item> load(const fs::path& path, ComponentFilter filter) {
  const Safetensors st(path);
  const Json meta = read_meta_json(st, path);
  const std::string path_u8 = parse::utf8_from_path(path);
  const std::string fallback_name = parse::utf8_from_path(path.stem());
  if (str_or(meta, "kind") == "bundle") {
    if (int_or(meta, "_format_version", 0) != 5)
      fail(path_u8 + ": unsupported RefMod bundle _format_version (expected 5)");
    const auto it = meta.find("members");
    if (it == meta.end() || !it->is_array() || it->empty() || it->size() > k_max_bundle_members)
      fail(path_u8 + ": RefMod bundle must contain 1..256 members");
    std::vector<Item> items;
    items.reserve(it->size());
    for (std::size_t i = 0; i < it->size(); ++i) {
      const Json& member = (*it)[i];
      if (!member.is_object()) fail(path_u8 + ": malformed bundle member " + std::to_string(i));
      const std::string tname = "ref_" + std::to_string(i);
      const Kind kind = infer_kind(member, st.at(tname));
      if (!passes_filter(kind, filter)) continue;
      items.push_back(parse_item(member, st, tname, fallback_name + "_" + std::to_string(i)));
    }
    return items;
  }
  const Kind kind = infer_kind(meta, st.at("latent"));
  if (!passes_filter(kind, filter)) return {};
  return {parse_item(meta, st, "latent", fallback_name)};
}

void save(const fs::path& path, std::span<const Item> items, std::string_view bundle_name, Dtype store_dtype) {
  if (items.empty() || items.size() > k_max_bundle_members)
    fail("save requires 1..256 items");
  const std::size_t elem_bytes = dtype_elem_bytes(store_dtype);
  const char* dtype_str = dtype_name(store_dtype);
  for (std::size_t i = 0; i < items.size(); ++i)
    validate_item(items[i], "item " + std::to_string(i));

  std::vector<TensorSpec> specs;
  specs.reserve(items.size());
  OrderedJson meta;
  if (items.size() == 1) {
    const Item& item = items[0];
    std::vector<std::int64_t> shape =
        item.kind == Kind::audio
            ? std::vector<std::int64_t>{1, model::audio_in, model::audio_streams, item.t}
            : std::vector<std::int64_t>{1, model::latent_channels, item.t, item.h, item.w};
    specs.push_back({"latent", dtype_str, std::move(shape), item.latent.size() * elem_bytes});
    meta = item_metadata_json(item);
    if (meta["name"].get<std::string>().empty()) meta["name"] = parse::utf8_from_path(path.stem());
  } else {
    OrderedJson members = OrderedJson::array();
    for (std::size_t i = 0; i < items.size(); ++i) {
      const Item& item = items[i];
      std::vector<std::int64_t> shape =
          item.kind == Kind::audio
              ? std::vector<std::int64_t>{1, model::audio_in, model::audio_streams, item.t}
              : std::vector<std::int64_t>{1, model::latent_channels, item.t, item.h, item.w};
      specs.push_back({"ref_" + std::to_string(i), dtype_str, std::move(shape), item.latent.size() * elem_bytes});
      OrderedJson m = item_metadata_json(item);
      if (m["name"].get<std::string>().empty()) m["name"] = "ref_" + std::to_string(i);
      members.push_back(std::move(m));
    }
    meta = OrderedJson::object();
    meta["_format_version"] = 5;
    meta["kind"] = "bundle";
    meta["name"] = bundle_name.empty() ? parse::utf8_from_path(path.stem()) : std::string(bundle_name);
    meta["members"] = std::move(members);
  }

  const std::array<std::pair<std::string, std::string>, 1> hdr = {{{std::string(k_meta_key), meta.dump()}}};
  SafetensorsStreamWriter writer(path, specs, hdr);
  for (const Item& item : items) write_tensor_data(writer, item.latent, store_dtype);
  writer.finish();
}

}
