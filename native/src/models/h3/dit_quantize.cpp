#include "models/common/quantize.h"
#include "models/h3/dit_weights_internal.h"
#include "tela/engine.h"
#include "tela/version.h"

#include "core/capacity.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

constexpr std::array<std::string_view, 2> k_h3_roots = {detail::root, ""};
constexpr int k_nvfp4_cache_schema_version = 5;
constexpr std::string_view k_nvfp4_calib_name = linear::nvfp4::k_calib_name_v2;
constexpr std::string_view k_nvfp4_hess_calib_name = "hessian_nvfp4_schur_r32_v2";
constexpr std::size_t k_fold_gemm_scratch_bytes = std::size_t(64) << 20;
constexpr int k_max_act_sample_rows = 512;
constexpr float k_default_av_lambda_nvfp4 = 0.35f;
constexpr float k_default_av_lambda_int4 = 0.25f;
constexpr float k_default_av_ratio_cap = 6.0f;
constexpr std::string_view k_convrot256_json =
    R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";

quant::ActScalesSpec h3_act_scales_spec(bool is_image_model) noexcept {
  if (is_image_model) {
    return {.primary_filename = "h3-image-act-scales.safetensors",
            .fallback_filename = "h3-act-scales.safetensors",
            .model_label = "H3-Image"};
  }
  return {.primary_filename = "h3-act-scales.safetensors",
          .fallback_filename = {},
          .model_label = "H3"};
}

template <class T>
std::span<const std::byte> vec_bytes(const std::vector<T>& v) {
  return std::as_bytes(std::span<const T>(v));
}

std::span<const std::byte> view_bytes(const TensorView& v) { return {v.data, v.bytes}; }

struct QuantConfig {
  quant::Format format = quant::Format::w4a4;
  linear::int4::CalibrateOptions int4_opts{};
  int group_size = linear::int4::default_group_size;
  int max_rank = 0;
  int hadamard = 0;
  bool use_hess = false;
  float av_lambda = k_default_av_lambda_int4;
  std::uint64_t keep_int8_mask = 0;
  std::string_view tag = "w4a4";
  std::string_view cal_name = {};

  static QuantConfig make(quant::Format fmt, const W4A4LoadOptions& opts) {
    QuantConfig cfg;
    cfg.format = fmt;
    cfg.use_hess = !opts.hessians_dir.empty();
    cfg.keep_int8_mask = opts.keep_int8_blocks_mask;
    if (fmt == quant::Format::w4a4) {
      cfg.int4_opts = linear::int4::default_calibrate_options();
      if (cfg.use_hess) cfg.int4_opts.hessians_dir = opts.hessians_dir;
      cfg.group_size = cfg.int4_opts.group_size;
      cfg.av_lambda = opts.av_lambda >= 0.f ? opts.av_lambda : k_default_av_lambda_int4;
    } else {
      cfg.hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
      cfg.max_rank = linear::nvfp4::k_default_rank;
      cfg.av_lambda = opts.av_lambda >= 0.f ? opts.av_lambda : k_default_av_lambda_nvfp4;
      cfg.tag = "nvfp4";
      cfg.cal_name = cfg.use_hess ? k_nvfp4_hess_calib_name : k_nvfp4_calib_name;
    }
    return cfg;
  }

  bool is_nvfp4() const { return format == quant::Format::nvfp4; }
  bool keep_int8(int block_idx) const noexcept {
    return block_idx >= 0 && block_idx < 64 && ((keep_int8_mask >> block_idx) & 1ull) != 0;
  }
  linear::Format block_format(int block_idx) const noexcept {
    return keep_int8(block_idx) ? linear::Format::int8 : (is_nvfp4() ? linear::Format::nvfp4 : linear::Format::int4);
  }
  std::string first_quant_probe_layer() const {
    for (int b = 0; b < block_count; ++b)
      if (!keep_int8(b)) return "blocks." + std::to_string(b) + ".attn.qkv_proj";
    return "blocks.0.attn.qkv_proj";
  }
  const char* hadamard_label() const { return hadamard == linear::nvfp4::k_block_elems ? "16" : "none"; }
  detail::QuantMetadataInput metadata_input(bool self_contained, const std::filesystem::path& act_scales_path,
                                            std::string_view schema_tag) const {
    return {.format = format,
            .int4_opts = int4_opts,
            .group_size = group_size,
            .max_rank = max_rank,
            .hadamard = hadamard,
            .use_hess = use_hess,
            .av_lambda = av_lambda,
            .keep_int8_mask = keep_int8_mask,
            .cal_name = cal_name,
            .self_contained = self_contained,
            .act_scales_path = act_scales_path,
            .schema_tag = schema_tag};
  }
  std::string nvfp4_schema_tag(std::string_view hess_id) const {
    std::string out = quant::nvfp4_cache_tag(hadamard, max_rank, k_nvfp4_cache_schema_version, cal_name);
    if (use_hess) out += std::format("hess={}|av_lam={:.4g}|", hess_id, av_lambda);
    if (keep_int8_mask != 0) out += "keep_int8=" + format_keep_int8_blocks(keep_int8_mask) + "|";
    return out;
  }
};

struct LayerPayload {
  linear::Format format = linear::Format::int4;
  std::span<const std::byte> weight, scale, scale2, smooth, lora_up, lora_down;
  int rank = 0;
  int group_size = 0;
  std::vector<float> int8_scales;
};

struct StagingBufs {
  std::size_t ws_bytes = 0, ld_bytes = 0, sm_bytes = 0;
  void* d_ws = nullptr;
  bf16 *d_ld = nullptr, *d_sm = nullptr;

  std::size_t total_bytes() const {
    return round_up(ws_bytes, std::size_t(256)) + round_up(ld_bytes, std::size_t(256)) +
           round_up(sm_bytes, std::size_t(256));
  }

  void alloc(Heap& scratch) {
    if (ws_bytes > 0) d_ws = scratch.alloc(ws_bytes, 256);
    if (ld_bytes > 0) d_ld = static_cast<bf16*>(scratch.alloc(ld_bytes, 256));
    if (sm_bytes > 0) d_sm = static_cast<bf16*>(scratch.alloc(sm_bytes, 256));
  }
};

struct CachePlan {
  std::string key;
  std::filesystem::path path;
  std::string schema_tag;
};

void report_progress(const CalibrateProgress& cb, std::string_view tag, std::string_view verb, int done, int total,
                     Clock::time_point t0, std::string_view key, bool log_periodic) {
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (cb) cb(done, total, elapsed_ms, key);
  else if (log_periodic && done % 10 == 0)
    log(tag, std::format("{} [{}/{}] ({:.1f} s)", verb, done, total, elapsed_ms / 1000.0));
}

void log_load_summary(const QuantConfig& cfg, std::string_view label, const std::filesystem::path& path,
                      std::string_view cache_key, std::span<const LayerPayload> views, double gib, double secs,
                      int resident) {
  const std::string fname = path.filename().string();
  if (cfg.is_nvfp4()) {
    const auto it = std::find_if(views.begin(), views.end(),
                                 [](const LayerPayload& v) { return v.format == linear::Format::nvfp4; });
    const bool smoothed = it != views.end() && !it->smooth.empty();
    const int rank = it != views.end() ? it->rank : 0;
    log(cfg.tag, std::format("{} ({:.2f} GiB · {:.2f} s · r={} · hadamard={} · smooth={} · resident={}/{} · {})", label,
                             gib, secs, rank, cfg.hadamard_label(), smoothed ? "on" : "off", resident, block_count, fname));
  } else if (cache_key.empty()) {
    log(cfg.tag, std::format("{} ({:.1f} GiB · loaded in {:.2f} s · {})", label, gib, secs, fname));
  } else {
    log(cfg.tag, std::format("{} (key={} · {:.1f} GiB · loaded in {:.2f} s · {})", label, cache_key, gib, secs, fname));
  }
}

void log_cache_miss(const QuantConfig& cfg, std::string_view cache_key, int resident) {
  if (cfg.is_nvfp4()) {
    log(cfg.tag, std::format("cache miss (key={}) · calibrating {} blocks ({} · r={} · hadamard={} · resident={}/{})...",
                             cache_key, block_count, cfg.cal_name, cfg.max_rank, cfg.hadamard_label(), resident, block_count));
  } else {
    log(cfg.tag, std::format("cache miss (key={}) · calibrating {} blocks ({} r={} + Walsh-Had H_{} + group-{} INT4 · resident={}/{})...",
                             cache_key, block_count, cfg.use_hess ? "Full-Hessian GPTQ" : "HSVDQuant DiagGPTQ",
                             cfg.max_rank, cfg.group_size, cfg.group_size, resident, block_count));
  }
}

void log_export_summary(const QuantConfig& cfg, const std::filesystem::path& out_path,
                        const std::filesystem::path& act_scales_path, const lora::Stack& stack, double gib, double secs) {
  const std::string keep_tag =
      cfg.keep_int8_mask != 0 ? (" · keep_int8=" + format_keep_int8_blocks(cfg.keep_int8_mask)) : std::string{};
  if (cfg.is_nvfp4()) {
    const auto folded = static_cast<std::size_t>(std::count_if(
        stack.files.begin(), stack.files.end(), [](const lora::File& lf) { return lf.apply == lora::Apply::fold; }));
    const std::string src_label = cfg.use_hess ? "hessian_av" : act_scales_path.filename().string();
    log(cfg.tag, std::format("exported self-contained ({:.2f} GiB · {} · r={} · hadamard={} · act_scales={} · folded_loras={}{} · {:.2f} s · {})",
                             gib, cfg.cal_name, cfg.max_rank, cfg.hadamard_label(), src_label,
                             folded, keep_tag, secs, out_path.string()));
  } else {
    log(cfg.tag, std::format("exported self-contained ({:.2f} GiB · g={} · r={}{} · {:.2f} s · {})", gib, cfg.group_size,
                             cfg.max_rank, keep_tag, secs, out_path.string()));
  }
}

std::vector<quant::LinearSpec> build_block_specs(std::span<const lora::Linear> block_gemms, QuantConfig& cfg) {
  const std::size_t count = block_gemms.size();
  std::vector<quant::LinearSpec> specs;
  specs.reserve(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int blk = static_cast<int>(idx / 4);
    const int r =
        cfg.is_nvfp4() ? linear::nvfp4::k_default_rank : linear::int4::calibration_rank_for_block(blk, block_count);
    specs.push_back({detail::strip_diffusion_prefix(block_gemms[idx].key), block_gemms[idx].key, block_gemms[idx].rows,
                     block_gemms[idx].cols, blk, r});
  }
  cfg.max_rank = quant::layer_bounds(specs).max_rank;
  return specs;
}

std::size_t layer_weight_bytes(const quant::LinearSpec& sp, linear::Format fmt, int rank, int grp, bool has_smooth) {
  if (fmt == linear::Format::int8) return linear::weight_bytes(linear::Format::int8, sp.rows, sp.cols);
  return fmt == linear::Format::nvfp4 ? linear::nvfp4::weight_bytes(sp.rows, sp.cols, has_smooth, rank)
                                      : linear::int4::weight_bytes(sp.rows, sp.cols, rank, grp);
}

std::optional<std::string_view> detect_h3_quant_prefix(const Safetensors& file, quant::Format format) {
  for (int b = 0; b < block_count; ++b) {
    const std::string probe = "blocks." + std::to_string(b) + ".attn.qkv_proj";
    if (const auto pfx = quant::detect_block_prefix(file, format, probe, k_h3_roots); pfx) return pfx;
  }
  return std::nullopt;
}

LayerPayload inspect_int8_layer(const Safetensors& file, const std::string& pfx, const quant::LinearSpec& sp) {
  const TensorView& w = expect_tensor(file, pfx + ".weight", Dtype::i8, {sp.rows, sp.cols});
  const TensorView& ws = quant::check_int8_row_scales(file, pfx, sp.rows);
  quant::verify_convrot_256(file, pfx, sp.cols);
  const bool direct_row_f32 = ws.dtype == Dtype::f32 && ws.bytes == std::size_t(sp.rows) * sizeof(float);
  LayerPayload out{linear::Format::int8, view_bytes(w), direct_row_f32 ? view_bytes(ws) : std::span<const std::byte>{},
                   {}, {}, {}, {}, 0, 256};
  if (!direct_row_f32) {
    out.int8_scales.resize(static_cast<std::size_t>(sp.rows));
    quant::read_int8_row_scales(file, pfx, sp.rows, out.int8_scales.data());
  }
  return out;
}

LayerPayload inspect_w4a4_layer(const Safetensors& file, const std::filesystem::path& path, const std::string& pfx,
                                const quant::LinearSpec& sp) {
  const TensorView& lu = file.at(pfx + ".lora_up");
  const TensorView& ws = file.at(pfx + ".w_scale");
  if (lu.shape.size() != 2 || ws.shape.size() != 2)
    throw std::runtime_error(path.string() + ": unexpected tensor rank on " + pfx);
  const std::int64_t r64 = lu.shape[1];
  if (r64 <= 0 || r64 > linear::int4::max_rank || (r64 % 8) != 0)
    throw std::runtime_error(path.string() + ": invalid W4A4 rank " + std::to_string(r64) + " on " + pfx +
                             " (must be 8..64, multiple of 8)");
  const int rank = static_cast<int>(r64);
  const int grp = (ws.shape[1] > 0 && sp.cols % ws.shape[1] == 0) ? static_cast<int>(sp.cols / ws.shape[1]) : 0;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error(path.string() + ": unsupported w_scale group size on " + pfx);
  const TensorView& qw = expect_tensor(file, pfx + ".q_weight", Dtype::u8, {sp.rows, sp.cols / 2});
  expect_tensor(file, pfx + ".w_scale", Dtype::f16, {sp.rows, sp.cols / grp});
  expect_tensor(file, pfx + ".lora_up", Dtype::bf16, {sp.rows, rank});
  const TensorView& ld = expect_tensor(file, pfx + ".lora_down", Dtype::bf16, {rank, sp.cols});
  const TensorView& sm = expect_tensor(file, pfx + ".smooth_scale", Dtype::bf16, {sp.cols});
  return {linear::Format::int4, view_bytes(qw), view_bytes(ws), {}, view_bytes(sm), view_bytes(lu), view_bytes(ld),
          rank, grp};
}

LayerPayload inspect_nvfp4_layer(const Safetensors& file, const std::filesystem::path& path, const std::string& pfx,
                                 const quant::LinearSpec& sp) {
  if (const auto spec = quant::parse_comfy_quant(file, pfx);
      spec && spec->format.find("nvfp4") != std::string::npos) {
    throw std::runtime_error(path.string() + ": unsupported ComfyUI NVFP4 checkpoint (" + spec->source +
                             " uses CUTLASS 128x4 swizzled scales; export linear ModelOpt scales via "
                             "`tela quantize --format nvfp4`)");
  }
  const TensorView& w = expect_tensor(file, pfx + ".weight", Dtype::u8, {sp.rows, sp.cols / 2});
  const TensorView& ws =
      expect_tensor(file, pfx + ".weight_scale", Dtype::f8_e4m3, {sp.rows, sp.cols / linear::nvfp4::k_block_elems});
  const TensorView& ws2 = file.at(pfx + ".weight_scale_2");
  const bool valid_s2 = ws2.shape.empty() || (ws2.shape.size() == 1 && ws2.shape[0] == 1);
  if (ws2.dtype != Dtype::f32 || !valid_s2 || ws2.bytes != sizeof(float))
    throw std::runtime_error(path.string() + ": NVFP4 weight_scale_2 mismatch on " + pfx);
  LayerPayload out{linear::Format::nvfp4, view_bytes(w), view_bytes(ws), view_bytes(ws2), {}, {}, {}, 0,
                   linear::nvfp4::k_block_elems};
  if (file.has(pfx + ".smooth_scale"))
    out.smooth = view_bytes(expect_tensor(file, pfx + ".smooth_scale", Dtype::bf16, {sp.cols}));
  const bool has_lu = file.has(pfx + ".lora_up");
  if (has_lu != file.has(pfx + ".lora_down"))
    throw std::runtime_error(path.string() + ": partial NVFP4 SVDQuant factors on " + pfx);
  if (has_lu) {
    const TensorView& lu = expect_tensor(file, pfx + ".lora_up", Dtype::bf16, {sp.rows, linear::nvfp4::k_default_rank});
    const TensorView& ld =
        expect_tensor(file, pfx + ".lora_down", Dtype::bf16, {linear::nvfp4::k_default_rank, sp.cols});
    out.lora_up = view_bytes(lu);
    out.lora_down = view_bytes(ld);
    out.rank = linear::nvfp4::k_default_rank;
  }
  return out;
}

std::optional<std::string> find_int8_prefix(const Safetensors& file, std::string_view quant_root,
                                            const std::string& key) {
  for (std::string_view root : std::array<std::string_view, 3>{detail::root, quant_root, ""}) {
    const std::string pfx = std::string(root) + key;
    if (file.has(pfx + ".weight") && file.at(pfx + ".weight").dtype == Dtype::i8 && file.has(pfx + ".weight_scale") &&
        quant::has_comfy_quant(file, pfx))
      return pfx;
  }
  return std::nullopt;
}

std::vector<LayerPayload> inspect_layers(QuantConfig& cfg, const Safetensors& file, const std::filesystem::path& path,
                                         std::span<const quant::LinearSpec> specs) {
  if (cfg.is_nvfp4()) cfg.hadamard = quant::detail::parse_nvfp4_hadamard(file, path);
  const auto pfx_opt = detect_h3_quant_prefix(file, cfg.format);
  if (!pfx_opt) {
    throw std::runtime_error(path.string() +
                             (cfg.is_nvfp4() ? ": missing NVFP4 block tensors (*.weight_scale_2)"
                                             : ": missing W4A4 block tensors (*.q_weight)"));
  }
  std::vector<LayerPayload> views;
  views.reserve(specs.size());
  int quant_blocks = 0;
  for (int b = 0; b < block_count; ++b) {
    linear::Format blk_fmt = linear::Format::int8;
    for (int j = 0; j < 4; ++j) {
      const quant::LinearSpec& sp = specs[std::size_t(b) * 4 + j];
      const std::string qpfx = std::string(*pfx_opt) + sp.key;
      LayerPayload lp;
      if (cfg.is_nvfp4() && file.has(qpfx + ".weight_scale_2")) {
        lp = inspect_nvfp4_layer(file, path, qpfx, sp);
      } else if (!cfg.is_nvfp4() && file.has(qpfx + ".q_weight")) {
        lp = inspect_w4a4_layer(file, path, qpfx, sp);
      } else if (const auto i8_pfx = find_int8_prefix(file, *pfx_opt, sp.key); i8_pfx) {
        lp = inspect_int8_layer(file, *i8_pfx, sp);
      } else {
        throw std::runtime_error(path.string() + ": missing or unrecognized block tensors on " + sp.key);
      }
      if (j == 0) blk_fmt = lp.format;
      else if (lp.format != blk_fmt)
        throw std::runtime_error(path.string() + ": inconsistent linear formats inside blocks." + std::to_string(b));
      views.push_back(lp);
    }
    if (blk_fmt != linear::Format::int8) ++quant_blocks;
  }
  if (quant_blocks == 0) throw std::runtime_error(path.string() + ": checkpoint has zero 4-bit blocks");
  return views;
}

linear::Weight upload_layer(detail::Load& l, const Safetensors* src_file, const QuantConfig& cfg,
                            const quant::LinearSpec& sp, const LayerPayload& p, const StagingBufs& stage, void* out_mem,
                            std::vector<HostCopy>* host_copies = nullptr, std::byte* host_blk = nullptr,
                            std::uintptr_t stage_base = 0, const detail::QuantBorrowPlan& borrow = {}) {
  auto slice = [&](std::span<const std::byte> span) {
    return src_file ? src_file->slice(span.data(), span.size())
                    : ByteSource{span.data(), span.size(), nullptr, 0};
  };
  std::vector<DevCopy> batch;
  batch.reserve(6);
  auto enqueue_codes = [&](void* dst_codes) {
    if (borrow.codes) return;
    if (host_copies && host_blk) {
      const std::size_t codes_intra = reinterpret_cast<std::uintptr_t>(dst_codes) - stage_base;
      host_copies->push_back({host_blk + codes_intra, slice(p.weight)});
    } else {
      batch.push_back({dst_codes, slice(p.weight)});
    }
  };

  if (p.format == linear::Format::int8) {
    linear::Weight out = detail::wrap_weight(out_mem, linear::Format::int8, sp.rows, sp.cols);
    enqueue_codes(out.codes);
    if (!borrow.scale) {
      const ByteSource sc_src =
          !p.int8_scales.empty()
              ? ByteSource{reinterpret_cast<const std::byte*>(p.int8_scales.data()),
                           p.int8_scales.size() * sizeof(float), nullptr, 0}
              : slice(p.scale);
      batch.push_back({out.scale, sc_src});
    }
    detail::upload_batch(l, batch);
    return out;
  }
  if (p.format == linear::Format::int4) {
    linear::Weight out = linear::int4::place_weight(out_mem, sp.rows, sp.cols, p.rank, p.group_size);
    enqueue_codes(out.codes);
    if (!borrow.lora_up) batch.push_back({const_cast<bf16*>(out.lora_up), slice(p.lora_up)});
    batch.push_back({stage.d_ws, slice(p.scale)});
    const bool skip_lora_down = borrow.lora_down && p.smooth.empty();
    if (!skip_lora_down) {
      batch.push_back({stage.d_ld, slice(p.lora_down)});
      batch.push_back({stage.d_sm, slice(p.smooth)});
    }
    detail::upload_batch(l, batch);
    linear::int4::prepare_weight(static_cast<const __half*>(stage.d_ws), skip_lora_down ? nullptr : stage.d_ld,
                                 skip_lora_down ? nullptr : stage.d_sm, out, l.stream);
    return out;
  }
  const bool has_sm = !p.smooth.empty();
  linear::Weight out = linear::nvfp4::place_weight(out_mem, sp.rows, sp.cols, cfg.hadamard, has_sm, p.rank);
  enqueue_codes(out.codes);
  batch.push_back({stage.d_ws, slice(p.scale)});
  batch.push_back({out.scale, slice(p.scale2)});
  if (has_sm && (!borrow.smooth || p.rank > 0))
    batch.push_back({const_cast<bf16*>(out.smooth_scale), slice(p.smooth)});
  const bool skip_lora_down = p.rank > 0 && borrow.lora_down && !has_sm;
  if (p.rank > 0) {
    if (!borrow.lora_up) batch.push_back({const_cast<bf16*>(out.lora_up), slice(p.lora_up)});
    if (!skip_lora_down) batch.push_back({stage.d_ld, slice(p.lora_down)});
  }
  detail::upload_batch(l, batch);
  linear::nvfp4::pack_weight_scales(static_cast<const std::uint8_t*>(stage.d_ws),
                                    const_cast<std::uint8_t*>(out.block_scale), sp.rows, sp.cols, l.stream);
  if (p.rank > 0 && !skip_lora_down) {
    linear::nvfp4::fold_smooth_lora_down(stage.d_ld, out.smooth_scale, const_cast<bf16*>(out.lora_down), p.rank, sp.cols,
                                         l.stream);
  }
  return out;
}

void write_host_payload(SafetensorsStreamWriter& writer, const LayerPayload& p) {
  writer.write_host(p.weight.data(), p.weight.size());
  writer.write_host(p.scale.data(), p.scale.size());
  if (p.format == linear::Format::int8) {
    writer.write_host(k_convrot256_json.data(), k_convrot256_json.size());
  } else if (p.format == linear::Format::nvfp4) {
    writer.write_host(p.scale2.data(), p.scale2.size());
    writer.write_host(p.smooth.data(), p.smooth.size());
    if (!p.lora_up.empty()) {
      writer.write_host(p.lora_up.data(), p.lora_up.size());
      writer.write_host(p.lora_down.data(), p.lora_down.size());
    }
  } else {
    writer.write_host(p.lora_up.data(), p.lora_up.size());
    writer.write_host(p.lora_down.data(), p.lora_down.size());
    writer.write_host(p.smooth.data(), p.smooth.size());
  }
}

void append_layer_specs(const QuantConfig& cfg, std::span<const quant::LinearSpec> specs, std::vector<TensorSpec>& out) {
  if (!cfg.is_nvfp4() && cfg.group_size != 64 && cfg.group_size != 128 && cfg.group_size != 256)
    throw std::runtime_error("w4a4 writer: unsupported group_size " + std::to_string(cfg.group_size));
  out.reserve(out.size() + specs.size() * 6);
  for (const quant::LinearSpec& sp : specs) {
    if (cfg.keep_int8(sp.block_idx)) {
      const std::string base = std::string(detail::root) + sp.key;
      out.push_back({base + ".weight", "I8", {sp.rows, sp.cols}, std::uint64_t(sp.rows) * sp.cols});
      out.push_back({base + ".weight_scale", "F32", {sp.rows, 1}, std::uint64_t(sp.rows) * sizeof(float)});
      out.push_back({base + ".comfy_quant", "U8", {static_cast<std::int64_t>(k_convrot256_json.size())},
                     k_convrot256_json.size()});
      continue;
    }
    if (!cfg.is_nvfp4()) {
      if (sp.cols % cfg.group_size != 0)
        throw std::runtime_error("w4a4 writer: k (" + std::to_string(sp.cols) + ") not divisible by group_size " +
                                 std::to_string(cfg.group_size));
      const int lr = sp.rank > 0 ? sp.rank : cfg.max_rank;
      out.push_back({sp.key + ".q_weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
      out.push_back({sp.key + ".w_scale", "F16", {sp.rows, sp.cols / cfg.group_size},
                     std::uint64_t(sp.rows) * (sp.cols / cfg.group_size) * 2});
      out.push_back({sp.key + ".lora_up", "BF16", {sp.rows, lr}, std::uint64_t(sp.rows) * lr * 2});
      out.push_back({sp.key + ".lora_down", "BF16", {lr, sp.cols}, std::uint64_t(lr) * sp.cols * 2});
      out.push_back({sp.key + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * 2});
    } else {
      const std::string base = "model." + sp.full_key;
      out.push_back({base + ".weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
      out.push_back({base + ".weight_scale", "F8_E4M3", {sp.rows, sp.cols / linear::nvfp4::k_block_elems},
                     std::uint64_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems)});
      out.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
      out.push_back({base + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * sizeof(bf16)});
      if (cfg.max_rank > 0) {
        out.push_back(
            {base + ".lora_up", "BF16", {sp.rows, cfg.max_rank}, std::uint64_t(sp.rows) * cfg.max_rank * sizeof(bf16)});
        out.push_back(
            {base + ".lora_down", "BF16", {cfg.max_rank, sp.cols}, std::uint64_t(cfg.max_rank) * sp.cols * sizeof(bf16)});
      }
    }
  }
}

struct QuantMetadataFields {
  bool is_nvfp4 = false;
  bool self_contained = false;
  std::string format;
  std::string self_contained_str;
  std::string group_size;
  std::string hadamard;
  std::string rank;
  std::string calibrator;
  std::string act_scales;
  std::string scale_dtype;
  std::string cache_tag;
  std::string weight_scale_search;
  std::string clip_w;
  std::string damping;
  std::string diag_gptq;
  std::string gamma;
  std::string iters;
  std::string smooth_alpha;
  std::string smooth_stat;
  std::string symmetric_7;
  std::string group_actorder;
  std::string av_lambda;
  std::string keep_int8_blocks;
};

QuantMetadataFields populate_quant_metadata_fields(const detail::QuantMetadataInput& in) {
  QuantMetadataFields f;
  f.is_nvfp4 = (in.format == quant::Format::nvfp4);
  f.self_contained = in.self_contained;
  f.self_contained_str = in.self_contained ? "true" : "false";
  f.rank = std::to_string(in.max_rank);
  if (in.use_hess) {
    f.act_scales = "hessian_av";
    f.av_lambda = std::format("{:.4g}", in.av_lambda);
  } else if (!in.act_scales_path.empty()) {
    f.act_scales = in.act_scales_path.filename().string();
  }
  if (in.keep_int8_mask != 0) f.keep_int8_blocks = format_keep_int8_blocks(in.keep_int8_mask);

  if (f.is_nvfp4) {
    f.format = "nvfp4";
    f.group_size = std::to_string(linear::nvfp4::k_block_elems);
    f.scale_dtype = "F8_E4M3";
    f.hadamard = (in.hadamard == linear::nvfp4::k_block_elems) ? "16" : "none";
    f.calibrator = std::string(in.cal_name);
    f.cache_tag = std::string(in.schema_tag);
    f.weight_scale_search = "awq_4over6";
  } else {
    const auto& o = in.int4_opts;
    const bool diag = !in.use_hess && o.diag_gptq && o.gamma > 0.f && in.group_size == 256;
    f.format = in.self_contained ? "tela_w4a4_v1" : "h3_svdquant_w4a4_v1";
    f.group_size = std::to_string(in.group_size);
    f.hadamard = "walsh";
    f.calibrator = in.use_hess ? "native_full_hessian_gptq" : (diag ? "native_hsvd_diag_gptq" : "native_hsvd_rtn");
    f.clip_w = in.use_hess ? "gptq_10pt" : (o.clip_w <= 0.f ? "auto_10pt" : std::format("{:.3g}", o.clip_w));
    f.damping = std::format("{:.3g}", o.damping);
    f.diag_gptq = diag ? "true" : "false";
    f.gamma = std::format("{:.3g}", o.gamma);
    f.iters = std::to_string(o.iters);
    f.smooth_alpha = std::format("{:.3g}", o.alpha);
    f.smooth_stat = "rms";
    f.symmetric_7 = "False";
    if (in.use_hess) f.group_actorder = "true";
  }
  return f;
}

std::filesystem::path hessian_anchor_file(const std::filesystem::path& hess_dir) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(hess_dir / "video/manifest.json", ec) && !ec)
    return hess_dir / "video/manifest.json";
  return hess_dir / "manifest.json";
}

CachePlan resolve_cache_plan(const QuantConfig& cfg, const std::filesystem::path& checkpoint, const lora::Stack& stack,
                             const std::filesystem::path& act_scales_path, const W4A4LoadOptions& opts) {
  const std::filesystem::path key_scales = cfg.use_hess ? hessian_anchor_file(opts.hessians_dir) : act_scales_path;
  if (!cfg.is_nvfp4()) {
    std::string tag_override;
    if (cfg.use_hess || cfg.keep_int8_mask != 0) {
      const std::string hess_tag = cfg.use_hess ? quant::detail::hash_hessian_manifests(opts.hessians_dir) : std::string{};
      tag_override = std::format("h3_w4a4_v5|g={}|r={}|hess={}|av_lam={:.4g}|keep_int8={}|", cfg.group_size,
                                 cfg.max_rank, hess_tag, cfg.av_lambda, format_keep_int8_blocks(cfg.keep_int8_mask));
    }
    const std::string key =
        quant::build_cache_key(checkpoint, stack, key_scales, opts.adapter_overlay, tag_override, &cfg.int4_opts);
    return {key, linear::int4::default_cache_path(key), {}};
  }
  const std::string hess_tag = cfg.use_hess ? quant::detail::hash_hessian_manifests(opts.hessians_dir) : std::string{};
  const std::string schema_tag = cfg.nvfp4_schema_tag(hess_tag);
  std::string cal_key = cfg.use_hess ? std::format("{}:{}:{:.4g}", cfg.cal_name, hess_tag, cfg.av_lambda)
                                     : std::string(cfg.cal_name);
  if (cfg.keep_int8_mask != 0) cal_key += ":k8=" + format_keep_int8_blocks(cfg.keep_int8_mask);
  const std::string key = quant::build_nvfp4_cache_key(checkpoint, stack, key_scales, opts.adapter_overlay,
                                                       cfg.hadamard, cfg.max_rank, k_nvfp4_cache_schema_version, cal_key);
  return {key, linear::int4::default_cache_path(key, "nvfp4"), schema_tag};
}

struct CalibSession {
  const QuantConfig& cfg;
  std::optional<Safetensors> act_file;
  quant::LayerBounds bounds;
  bool populate_device = false;
  StagingBufs stage;
  std::optional<detail::HessianSource> hess_src;
  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng;
  std::unique_ptr<linear::int4::Calibrator> int4_cal;
  bf16* d_x_rms = nullptr;
  bf16* d_x_cal = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;

  CalibSession(const QuantConfig& c, const quant::LayerBounds& b, const std::filesystem::path& hess_dir,
               const std::filesystem::path& act_path, bool pop_dev)
      : cfg(c), bounds(b), populate_device(pop_dev) {
    if (!cfg.use_hess) act_file.emplace(act_path);
    if (cfg.is_nvfp4()) {
      if (!cfg.use_hess || populate_device) {
        stage.ws_bytes = std::size_t(b.max_rows) * (b.max_cols / linear::nvfp4::k_block_elems);
        stage.ld_bytes = cfg.max_rank > 0 ? std::size_t(cfg.max_rank) * b.max_cols * sizeof(bf16) : 0;
      }
    } else if (cfg.use_hess && populate_device) {
      stage.ws_bytes = std::size_t(b.max_rows) * (b.max_cols / cfg.group_size) * sizeof(__half);
      stage.ld_bytes = std::size_t(b.max_rank) * b.max_cols * sizeof(bf16);
      stage.sm_bytes = std::size_t(b.max_cols) * sizeof(bf16);
    }
    if (cfg.use_hess) {
      hess_src.emplace(detail::HessianSource::open(hess_dir));
      const int hr = cfg.is_nvfp4() ? std::max(cfg.max_rank, 32) : cfg.max_rank;
      hess_eng = std::make_unique<linear::hessian_gptq::Engine>(b.max_rows, b.max_cols, hr);
    } else if (!cfg.is_nvfp4()) {
      int4_cal = std::make_unique<linear::int4::Calibrator>(b.max_rows, b.max_cols, b.max_rank, cfg.int4_opts);
    }
  }

  std::size_t scratch_bytes(std::size_t base_bytes) const {
    std::size_t total = base_bytes + round_up(std::size_t(bounds.max_cols) * sizeof(bf16), std::size_t(256)) +
                        stage.total_bytes() + (std::size_t(384) << 20);
    if (hess_eng) {
      total += hess_eng->vram_bytes() + hessian::upper_tri_elems(bounds.max_cols) * sizeof(float) +
               std::size_t(bounds.max_cols) * bounds.max_cols * sizeof(double) +
               round_up(std::size_t(k_max_act_sample_rows) * bounds.max_cols * sizeof(bf16), std::size_t(256)) +
               (std::size_t(128) << 20);
    }
    return total;
  }

  void bind_scratch(detail::Load& l, Heap& scratch, std::size_t value_bytes, std::size_t stage_bytes,
                    std::size_t factor_bytes) {
    l.values = static_cast<float*>(scratch.alloc(value_bytes));
    l.stage = scratch.alloc(stage_bytes);
    if (factor_bytes > 0) {
      l.factors = scratch.alloc(factor_bytes);
      l.fold_scratch = scratch.alloc(k_fold_gemm_scratch_bytes, 256);
      l.fold_scratch_bytes = k_fold_gemm_scratch_bytes;
    }
    d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(bounds.max_cols) * sizeof(bf16), 256));
    stage.alloc(scratch);
    if (hess_eng) {
      d_x_cal = static_cast<bf16*>(
          scratch.alloc(std::size_t(k_max_act_sample_rows) * bounds.max_cols * sizeof(bf16), 256));
      d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(bounds.max_cols) * sizeof(float), 256));
      d_h_f64 = static_cast<double*>(scratch.alloc(std::size_t(bounds.max_cols) * bounds.max_cols * sizeof(double), 256));
    }
  }

  linear::Weight emit_host(detail::Load& l, const quant::LinearSpec& sp, const LayerPayload& payload, void* out_mem,
                           SafetensorsStreamWriter& writer) {
    write_host_payload(writer, payload);
    return populate_device ? upload_layer(l, nullptr, cfg, sp, payload, stage, out_mem) : linear::Weight{};
  }

  linear::Weight emit_kept_int8(detail::Load& l, const lora::Linear& lin, const quant::LinearSpec& sp, void* out_mem,
                                SafetensorsStreamWriter& writer) {
    const linear::Format stored = detail::check_linear(l, lin);
    const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
    if (!is_patched && stored == linear::Format::int8) {
      const std::string rel = detail::strip_diffusion_prefix(lin.key);
      const detail::ResolvedTensor rw = detail::resolve_tensor(l, rel + ".weight");
      const detail::ResolvedTensor rs = detail::resolve_tensor(l, rel + ".weight_scale");
      if (!rw.swap_row_halves && !rs.swap_row_halves) {
        const std::string stem = rs.name.ends_with(".weight_scale")
                                     ? rs.name.substr(0, rs.name.size() - std::string_view(".weight_scale").size())
                                     : rel;
        std::vector<float> expanded;
        const std::span<const std::byte> sc_bytes =
            quant::read_int8_row_scale_bytes(*rs.file, stem, sp.rows, expanded);
        const LayerPayload payload{linear::Format::int8, view_bytes(rw.file->at(rw.name)), sc_bytes, {}, {}, {}, {}, 0,
                                   256};
        return emit_host(l, sp, payload, out_mem, writer);
      }
    }
    detail::load_folded_fp32(l, lin);
    const linear::Weight dev_w = detail::wrap_weight(out_mem, linear::Format::int8, sp.rows, sp.cols);
    linear::quantize_weight(linear::Format::int8, l.values,
                            is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt, dev_w,
                            l.stream);
    write_dev(writer, dev_w.codes, std::size_t(sp.rows) * sp.cols, l.stream);
    write_dev(writer, dev_w.scale, std::size_t(sp.rows) * sizeof(float), l.stream);
    writer.write_host(k_convrot256_json.data(), k_convrot256_json.size());
    return dev_w;
  }

  linear::Weight calibrate_hessian(detail::Load& l, const quant::LinearSpec& sp, void* out_mem,
                                   SafetensorsStreamWriter& writer) {
    const auto [tri, x_rms] = hess_src->load_layer(sp.key, sp.cols, cfg.av_lambda, k_default_av_ratio_cap);
    detail::upload(l, d_x_rms, x_rms.data(), x_rms.size() * sizeof(bf16));
    detail::upload(l, d_tri_f32, tri.data(), tri.size() * sizeof(float));
    hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.cols, l.stream);

    float smooth_alpha = cfg.is_nvfp4() ? 0.20f : cfg.int4_opts.alpha;
    const detail::ActSamples samples = hess_src->load_act_samples(sp.key, sp.cols);
    if (samples.m_vid > 0) {
      detail::upload(l, d_x_cal, samples.rows.data(), samples.rows.size() * sizeof(bf16));
      if (cfg.is_nvfp4()) {
        static constexpr std::array<float, 5> k_nv_alphas = {0.0f, 0.10f, 0.20f, 0.30f, 0.40f};
        smooth_alpha = hess_eng
                           ->search_smooth_alpha(l.values, d_x_rms, d_x_cal, samples.m_vid, samples.m_aud, cfg.av_lambda,
                                                 sp.rows, sp.cols, linear::hessian_gptq::ActQuant::nvfp4, k_nv_alphas,
                                                 0.25f, 4.0f, l.stream, cfg.hadamard == linear::nvfp4::k_block_elems)
                           .best_alpha;
      } else {
        static constexpr std::array<float, 4> k_i4_alphas = {0.20f, 0.30f, 0.40f, 0.50f};
        smooth_alpha = hess_eng
                           ->search_smooth_alpha(l.values, d_x_rms, d_x_cal, samples.m_vid, samples.m_aud, cfg.av_lambda,
                                                 sp.rows, sp.cols, linear::hessian_gptq::ActQuant::int8_h256,
                                                 k_i4_alphas, 0.125f, 16.0f, l.stream)
                           .best_alpha;
      }
    }

    if (!cfg.is_nvfp4()) {
      const linear::hessian_gptq::Int4Config hcfg{.rank = sp.rank,
                                                  .group_size = cfg.group_size,
                                                  .outer_iters = cfg.int4_opts.iters,
                                                  .damping = cfg.int4_opts.damping,
                                                  .smooth_alpha = smooth_alpha,
                                                  .smooth_min = 0.125f,
                                                  .smooth_max = 16.0f,
                                                  .compute_baseline = false};
      const auto res = hess_eng->calibrate_int4_layer(l.values, d_x_rms, d_h_f64, sp.rows, sp.cols, hcfg, l.stream);
      return emit_host(l, sp,
                       {linear::Format::int4, vec_bytes(res.q_weight), vec_bytes(res.w_scale), {},
                        vec_bytes(res.smooth_scale), vec_bytes(res.lora_up), vec_bytes(res.lora_down), sp.rank,
                        cfg.group_size},
                       out_mem, writer);
    }
    const linear::hessian_gptq::Nvfp4Config hcfg{.rank = cfg.max_rank,
                                                 .outer_iters = cfg.max_rank > 0 ? 2 : 1,
                                                 .damping = 0.01,
                                                 .smooth_alpha = smooth_alpha,
                                                 .smooth_min = 0.25f,
                                                 .smooth_max = 4.0f,
                                                 .use_smooth = true,
                                                 .hadamard16 = (cfg.hadamard == linear::nvfp4::k_block_elems),
                                                 .group_actorder = true,
                                                 .compute_baseline = false};
    const auto res = hess_eng->calibrate_nvfp4_layer(l.values, d_x_rms, d_h_f64, sp.rows, sp.cols, hcfg, l.stream);
    return emit_host(l, sp,
                     {linear::Format::nvfp4, vec_bytes(res.q_weight), vec_bytes(res.block_scale),
                      std::as_bytes(std::span<const float>(&res.global_scale, 1)), vec_bytes(res.smooth_scale),
                      cfg.max_rank > 0 ? vec_bytes(res.lora_up) : std::span<const std::byte>{},
                      cfg.max_rank > 0 ? vec_bytes(res.lora_down) : std::span<const std::byte>{}, cfg.max_rank,
                      linear::nvfp4::k_block_elems},
                     out_mem, writer);
  }

  linear::Weight calibrate_fast(detail::Load& l, const quant::LinearSpec& sp, int layer_idx, void* out_mem,
                                SafetensorsStreamWriter& writer) {
    const TensorView& act_v = expect_tensor(*act_file, sp.key, Dtype::bf16, {sp.cols});
    detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
    if (!cfg.is_nvfp4()) {
      const int lr = sp.rank > 0 ? sp.rank : cfg.max_rank;
      linear::Weight out = linear::int4::place_weight(out_mem, sp.rows, sp.cols, lr, cfg.group_size);
      const auto raw = int4_cal->calibrate_layer(l.values, d_x_rms, sp.rows, sp.cols, layer_idx, out, l.stream);
      write_dev(writer, raw.q_weight, std::size_t(sp.rows) * (sp.cols / 2), l.stream);
      write_dev(writer, raw.w_scale_nk, std::size_t(sp.rows) * (sp.cols / cfg.group_size) * 2, l.stream);
      write_dev(writer, raw.lora_up, std::size_t(sp.rows) * lr * 2, l.stream);
      write_dev(writer, raw.lora_down_raw, std::size_t(lr) * sp.cols * 2, l.stream);
      write_dev(writer, raw.smooth_scale, std::size_t(sp.cols) * 2, l.stream);
      return out;
    }
    const linear::Weight nv_w = linear::nvfp4::place_weight(out_mem, sp.rows, sp.cols, cfg.hadamard, true, cfg.max_rank);
    linear::nvfp4::calibrate_weight(l.values, d_x_rms, nv_w, l.stream, cfg.max_rank > 0 ? stage.d_ld : nullptr);
    linear::nvfp4::unpack_weight_scales(nv_w.block_scale, static_cast<std::uint8_t*>(stage.d_ws), sp.rows, sp.cols,
                                        l.stream);
    write_dev(writer, nv_w.codes, std::size_t(sp.rows) * (sp.cols / 2), l.stream);
    write_dev(writer, stage.d_ws, std::size_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems), l.stream);
    write_dev(writer, nv_w.scale, sizeof(float), l.stream);
    write_dev(writer, nv_w.smooth_scale, std::size_t(sp.cols) * sizeof(bf16), l.stream);
    if (cfg.max_rank > 0) {
      write_dev(writer, nv_w.lora_up, std::size_t(sp.rows) * cfg.max_rank * sizeof(bf16), l.stream);
      write_dev(writer, stage.d_ld, std::size_t(cfg.max_rank) * sp.cols * sizeof(bf16), l.stream);
    }
    return nv_w;
  }

  linear::Weight run_layer(detail::Load& l, const lora::Linear& lin, const quant::LinearSpec& sp, int layer_idx,
                           void* out_mem, SafetensorsStreamWriter& writer) {
    if (cfg.keep_int8(sp.block_idx)) return emit_kept_int8(l, lin, sp, out_mem, writer);
    detail::load_folded_fp32(l, lin);
    return hess_eng ? calibrate_hessian(l, sp, out_mem, writer) : calibrate_fast(l, sp, layer_idx, out_mem, writer);
  }
};

struct OpenedCache {
  std::shared_ptr<Safetensors> file;
  std::vector<LayerPayload> views;
};

std::optional<OpenedCache> try_open_cache(QuantConfig& cfg, const CachePlan& cache,
                                          std::span<const quant::LinearSpec> specs) {
  std::optional<Safetensors> file = [&]() -> std::optional<Safetensors> {
    if (cfg.is_nvfp4()) {
      std::size_t expected = 0;
      for (const quant::LinearSpec& sp : specs)
        expected += cfg.keep_int8(sp.block_idx) ? 3u : (cfg.max_rank > 0 ? 6u : 4u);
      return quant::try_open_nvfp4_cache(cache.path, cfg.hadamard, cache.schema_tag, expected,
                                         cfg.first_quant_probe_layer(), k_h3_roots);
    }
    if (!std::filesystem::exists(cache.path)) return std::nullopt;
    try {
      return Safetensors(cache.path);
    } catch (const std::exception& err) {
      quant::detail::unlink_corrupt_cache(cfg.tag, cache.path, err.what());
      return std::nullopt;
    }
  }();
  if (!file) return std::nullopt;
  try {
    auto owner = std::make_shared<Safetensors>(std::move(*file));
    auto views = inspect_layers(cfg, *owner, cache.path, specs);
    return OpenedCache{std::move(owner), std::move(views)};
  } catch (const std::exception& err) {
    file.reset();
    quant::detail::unlink_corrupt_cache(cfg.tag, cache.path, err.what());
    return std::nullopt;
  }
}

int load_from_views(const QuantConfig& cfg, Model& model, detail::Load& l,
                    const std::shared_ptr<const Safetensors>& src_owner,
                    const std::filesystem::path& src_path, Heap& scratch, const W4A4LoadOptions& opts,
                    std::span<const quant::LinearSpec> specs, std::span<const LayerPayload> views,
                    std::size_t effective_budget_bytes, std::size_t adaln_value_bytes, std::size_t adaln_stage_bytes,
                    std::size_t adaln_factor_bytes, Clock::time_point t_load_start, std::string_view label,
                    std::string_view cache_key, std::size_t expected_branch_bytes, std::size_t branch_non_block_bytes) {
  StagingBufs stage;
  for (const LayerPayload& v : views) {
    if (v.format == linear::Format::int8) continue;
    stage.ws_bytes = std::max(stage.ws_bytes, v.scale.size());
    stage.ld_bytes = std::max(stage.ld_bytes, v.lora_down.size());
    if (v.format == linear::Format::int4) stage.sm_bytes = std::max(stage.sm_bytes, v.smooth.size());
  }
  const std::size_t adaln_fold_bytes =
      adaln_factor_bytes > 0 ? (adaln_value_bytes + adaln_stage_bytes + adaln_factor_bytes + k_fold_gemm_scratch_bytes) : 0;
  const std::size_t tmp_bytes = stage.total_bytes() + adaln_fold_bytes + (cfg.is_nvfp4() ? 0 : (std::size_t(8) << 20));
  const std::string progress_label = "load:" + src_path.filename().string();
  std::vector<HostCopy> host_copies;
  std::vector<std::pair<std::size_t, std::size_t>> d2h_ranges;
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, tmp_bytes,
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        return layer_weight_bytes(specs[idx], views[idx].format, views[idx].rank, views[idx].group_size,
                                  !views[idx].smooth.empty());
      },
      [&](int) {
        stage.alloc(scratch);
        if (adaln_factor_bytes > 0) {
          l.values = static_cast<float*>(scratch.alloc(adaln_value_bytes, 256));
          l.stage = scratch.alloc(adaln_stage_bytes, 256);
          l.factors = scratch.alloc(adaln_factor_bytes, 256);
          l.fold_scratch = scratch.alloc(k_fold_gemm_scratch_bytes, 256);
          l.fold_scratch_bytes = k_fold_gemm_scratch_bytes;
        }
      },
      [&](int i, int j, std::size_t idx) {
        const LayerPayload& v = views[idx];
        if (l.block_stage && j == 0) {
          host_copies.clear();
          d2h_ranges.clear();
          const std::size_t hdr_end = model.heap.used() - model.weights.block_offset[i];
          if (hdr_end > 0) d2h_ranges.push_back({0, hdr_end});
          l.block_host_copies = &host_copies;
          l.block_d2h_ranges = &d2h_ranges;
        }
        const std::size_t lbytes = layer_weight_bytes(specs[idx], v.format, v.rank, v.group_size, !v.smooth.empty());
        void* out_mem = l.alloc(lbytes);
        const std::uintptr_t stage_base = l.block_stage ? reinterpret_cast<std::uintptr_t>(l.block_stage) : 0;
        const detail::QuantBorrowPlan borrow = detail::plan_quant_borrow(
            l.block_stage && l.block_borrow, src_owner.get(), v.format, v.weight, v.scale, v.lora_up, v.smooth,
            v.lora_down);
        const bool borrow_codes = borrow.codes;
        std::byte* host_blk =
            (l.block_stage && !borrow_codes) ? model.heap.host_mut_at(model.weights.block_offset[i]) : nullptr;
        const linear::Weight out =
            upload_layer(l, src_owner.get(), cfg, specs[idx], v, stage, out_mem,
                         (l.block_stage && !borrow_codes) ? &host_copies : nullptr, host_blk, stage_base, borrow);
        if (l.block_stage) {
          const std::size_t layer_intra = reinterpret_cast<std::uintptr_t>(out_mem) - stage_base;
          detail::apply_quant_borrows(model.weights.block_offset[i], stage_base, layer_intra, lbytes, out,
                                      v.weight.size(), borrow, host_blk != nullptr, src_owner, &model.heap,
                                      d2h_ranges);
        }
        return out;
      },
      [&](int i) {
        model.weights.blocks[i].format = views[std::size_t(i) * 4].format;
        report_progress(opts.on_calibrate, cfg.tag, "loading", i + 1, block_count, t_load_start, progress_label, false);
      },
      false, false, expected_branch_bytes, branch_non_block_bytes);
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  if (os::plan_host_tier(src_owner->total_bytes(), 0, cuda::probe_host_budget(model.heap.device())) ==
      os::HostTier::disk) {
    src_owner->advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
  }
  const double secs = std::chrono::duration<double>(Clock::now() - t_load_start).count();
  const double gib = double(std::filesystem::file_size(src_path)) / double(std::size_t(1) << 30);
  log_load_summary(cfg, label, src_path, cache_key, views, gib, secs, resident);
  return resident;
}

void validate_export_source(const std::filesystem::path& checkpoint, const Safetensors& file, quant::Format target) {
  const bool is_nvfp4 = target == quant::Format::nvfp4;
  if (is_nvfp4 ? has_w4a4_blocks(file) : has_nvfp4_blocks(file))
    throw std::runtime_error(checkpoint.string() + (is_nvfp4 ? ": cannot export NVFP4 from a W4A4 checkpoint; pass an INT8 or BF16 checkpoint"
                                                             : ": cannot export W4A4 from an NVFP4 checkpoint; pass an INT8 or BF16 checkpoint"));
  if (is_nvfp4 ? is_self_contained_nvfp4(file) : is_self_contained_w4a4(file))
    throw std::runtime_error(checkpoint.string() + (is_nvfp4 ? ": checkpoint is already a self-contained NVFP4 model"
                                                             : ": checkpoint is already a self-contained W4A4 model"));
  if (is_nvfp4 ? has_nvfp4_blocks(file) : has_w4a4_blocks(file))
    throw std::runtime_error(checkpoint.string() + (is_nvfp4 ? ": cannot export from an NVFP4 sidecar; pass the base INT8/BF16 checkpoint"
                                                             : ": cannot export from a W4A4 sidecar; pass the base INT8/BF16 checkpoint"));
}

void export_self_contained(quant::Format format, const std::filesystem::path& checkpoint, const lora::Stack& stack,
                           const std::filesystem::path& out_path, cudaStream_t stream, const W4A4LoadOptions& opts) {
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  validate_export_source(checkpoint, file, format);

  std::optional<Safetensors> overlay_owner;
  Heap dummy_heap;
  detail::Load l = detail::make_load(checkpoint, file, stack, dummy_heap, stream, opts.adapter_overlay, overlay_owner);
  const bool has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  const PddConfig pdd = detail::detect_pdd_config(file, l);
  const H3Linears h3_lin = linears_for(has_audio, pdd.steps, has_audio ? pdd.audio_steps : 1, l.curve_dim);
  detail::ExportPrefix prefix = detail::prepare_export_prefix(l, h3_lin, true);
  const auto basis_src = resolve_folded_basis(file, checkpoint, stack, pdd.steps, has_audio);
  basis::ExportData basis_export;
  if (basis_src) {
    const auto streams = basis_streams(has_audio);
    basis::validate_streams(*basis_src->file, basis_src->path, streams, basis_src->strength);
    const auto active = std::span<const basis::StreamSpec>(streams).subspan(0, has_audio ? 2 : 1);
    basis_export = basis::prepare_export(*basis_src->file, basis_src->path, active, basis_src->strength, detail::root);
    prefix.specs.insert(prefix.specs.end(), basis_export.specs.begin(), basis_export.specs.end());
  }
  QuantConfig cfg = QuantConfig::make(format, opts);
  const std::uint64_t all_blocks_mask = (std::uint64_t(1) << block_count) - 1;
  if ((cfg.keep_int8_mask & all_blocks_mask) == all_blocks_mask)
    throw std::runtime_error("tela quantize: --keep-int8-blocks cannot keep all " + std::to_string(block_count) +
                             " blocks in INT8");
  const auto model_roots = parse::model_search_roots(opts.explicit_models_dir);
  const std::filesystem::path act_scales_path =
      cfg.use_hess ? std::filesystem::path{}
                   : quant::resolve_act_scales(opts.act_scales, checkpoint,
                                               h3_act_scales_spec(detail::is_image_checkpoint(file, l)), nullptr,
                                               model_roots);

  const auto specs = build_block_specs(h3_lin.block_gemms(), cfg);
  append_layer_specs(cfg, specs, prefix.specs);
  const auto leaf_name = [](const std::filesystem::path& p) -> std::string {
    if (p.empty()) return {};
    const std::filesystem::path n = p.lexically_normal();
    const std::string f = n.filename().string();
    return !f.empty() ? f : n.parent_path().filename().string();
  };
  const std::string schema_tag = cfg.is_nvfp4() ? cfg.nvfp4_schema_tag(leaf_name(opts.hessians_dir)) : std::string{};
  auto meta = detail::build_metadata(cfg.metadata_input(true, act_scales_path, schema_tag));
  if (const auto it = file.metadata().find("config"); it != file.metadata().end())
    meta.emplace_back("config", it->second);
  meta.insert(meta.end(), basis_export.metadata.begin(), basis_export.metadata.end());
  SafetensorsStreamWriter writer(out_path, prefix.specs, meta);

  CalibSession session(cfg, quant::layer_bounds(specs), opts.hessians_dir, act_scales_path, false);
  std::size_t max_out_bytes = prefix.max_ref_bf16_bytes;
  for (const quant::LinearSpec& sp : specs) {
    if (cfg.keep_int8(sp.block_idx))
      max_out_bytes = std::max(max_out_bytes, linear::weight_bytes(linear::Format::int8, sp.rows, sp.cols));
    else if (!cfg.use_hess)
      max_out_bytes = std::max(max_out_bytes, layer_weight_bytes(sp, cfg.block_format(sp.block_idx), sp.rank,
                                                                 cfg.group_size, true));
  }
  Heap scratch;
  session.bind_scratch(l, scratch, prefix.max_value_bytes, prefix.max_stage_bytes, prefix.max_factor_bytes);
  void* d_out = max_out_bytes > 0 ? scratch.alloc(max_out_bytes, 256) : nullptr;
  detail::write_export_prefix(l, prefix, d_out, writer);
  for (const std::vector<std::byte>& payload : basis_export.payloads)
    writer.write_host(payload.data(), payload.size());

  const auto blk_gemms = h3_lin.block_gemms();
  const std::string label = out_path.filename().string();
  const std::string_view verb = (!cfg.is_nvfp4() && cfg.use_hess) ? "exporting Full-Hessian" : "exporting";
  for (int i = 0; i < block_count; ++i) {
    for (int j = 0; j < 4; ++j) {
      const std::size_t idx = std::size_t(i) * 4 + j;
      (void)session.run_layer(l, blk_gemms[idx], specs[idx], static_cast<int>(idx), d_out, writer);
    }
    report_progress(opts.on_calibrate, cfg.tag, verb, i + 1, block_count, t0, label, true);
  }

  gpu::sync_setup(stream);
  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gib = double(std::filesystem::file_size(out_path)) / double(std::size_t(1) << 30);
  log_export_summary(cfg, out_path, act_scales_path, stack, gib, secs);
}

std::vector<std::string> verbatim_non_block_rel_names() {
  std::vector<std::string> names = {"adaln_t_table", "rope.inv_freq", "final_layer.norm.weight",
                                    "token_refiner.final_norm.weight"};
  constexpr const char* norms[4] = {"norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight"};
  for (int i = 0; i < refiner_block_count; ++i)
    for (const char* s : norms) names.push_back("token_refiner.blocks." + std::to_string(i) + "." + s);
  for (int i = 0; i < block_count; ++i)
    for (const char* s : norms) names.push_back("blocks." + std::to_string(i) + "." + s);
  return names;
}

}

std::uint64_t parse_keep_int8_blocks(std::string_view value, int max_blocks) {
  if (max_blocks <= 0 || max_blocks > 64)
    throw std::invalid_argument("keep-int8-blocks: max_blocks must be in [1, 64]");
  const std::string_view trimmed = parse::trim(value);
  const std::string low = parse::ascii_lower(trimmed);
  if (trimmed.empty() || low == "none" || low == "off") return 0;
  std::uint64_t mask = 0;
  for (const std::string_view raw_tok : parse::split(trimmed, ',')) {
    const std::string_view tok = parse::trim(raw_tok);
    if (tok.empty()) parse::fail("keep-int8-blocks", value, "empty block index");
    if (tok.front() == '-') parse::fail("keep-int8-blocks", value, "block index must be >= 0");
    int lo = 0, hi = 0;
    const std::size_t dots = tok.find("..");
    const std::size_t dash = (dots == std::string_view::npos) ? tok.find('-') : std::string_view::npos;
    if (dots != std::string_view::npos) {
      if (tok.find("..", dots + 2) != std::string_view::npos || tok.find('-') != std::string_view::npos)
        parse::fail("keep-int8-blocks", value, "invalid block range");
      lo = parse::number<int>("keep-int8-blocks", value, parse::trim(tok.substr(0, dots)));
      hi = parse::number<int>("keep-int8-blocks", value, parse::trim(tok.substr(dots + 2)));
    } else if (dash != std::string_view::npos) {
      if (tok.find('-', dash + 1) != std::string_view::npos)
        parse::fail("keep-int8-blocks", value, "invalid block range");
      lo = parse::number<int>("keep-int8-blocks", value, parse::trim(tok.substr(0, dash)));
      hi = parse::number<int>("keep-int8-blocks", value, parse::trim(tok.substr(dash + 1)));
    } else {
      lo = hi = parse::number<int>("keep-int8-blocks", value, tok);
    }
    if (lo > hi) parse::fail("keep-int8-blocks", value, "block range must satisfy start <= end");
    if (lo < 0 || hi >= max_blocks)
      parse::fail("keep-int8-blocks", value, "block index must be in [0, " + std::to_string(max_blocks - 1) + "]");
    for (int b = lo; b <= hi; ++b) mask |= (std::uint64_t(1) << b);
  }
  return mask;
}

std::string format_keep_int8_blocks(std::uint64_t mask, int max_blocks) {
  std::string out;
  int b = 0;
  while (b < max_blocks && b < 64) {
    if (((mask >> b) & 1ull) == 0) {
      ++b;
      continue;
    }
    int e = b;
    while (e + 1 < max_blocks && e + 1 < 64 && (((mask >> (e + 1)) & 1ull) != 0)) ++e;
    if (!out.empty()) out += ',';
    out += (e > b) ? (std::to_string(b) + "-" + std::to_string(e)) : std::to_string(b);
    b = e + 1;
  }
  return out;
}

bool has_w4a4_blocks(const Safetensors& file) {
  return detect_h3_quant_prefix(file, quant::Format::w4a4).has_value();
}

bool is_self_contained_w4a4(const Safetensors& file) {
  return has_w4a4_blocks(file) && detail::has_non_block_tensors(file);
}

bool has_nvfp4_blocks(const Safetensors& file) {
  return detect_h3_quant_prefix(file, quant::Format::nvfp4).has_value();
}

bool is_self_contained_nvfp4(const Safetensors& file) {
  return has_nvfp4_blocks(file) && detail::has_non_block_tensors(file);
}

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4) {
  export_self_contained(quant::Format::w4a4, checkpoint, stack, out_path, stream, w4a4);
}

void export_self_contained_nvfp4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                 const std::filesystem::path& out_path, cudaStream_t stream,
                                 const W4A4LoadOptions& opts) {
  export_self_contained(quant::Format::nvfp4, checkpoint, stack, out_path, stream, opts);
}

namespace detail {

QuantBorrowPlan plan_quant_borrow(bool enable, const Safetensors* src_file, linear::Format format,
                                  std::span<const std::byte> weight, std::span<const std::byte> scale,
                                  std::span<const std::byte> lora_up, std::span<const std::byte> smooth,
                                  std::span<const std::byte> lora_down) {
  QuantBorrowPlan borrow;
  if (!enable || !src_file) return borrow;
  auto take = [&](std::span<const std::byte> span, ByteSource& src) {
    if (span.empty()) return false;
    src = src_file->slice(span.data(), span.size());
    return src.file != nullptr && src.bytes == span.size();
  };
  if (!take(weight, borrow.code_src)) return borrow;
  borrow.codes = true;
  if (format == linear::Format::int8) {
    borrow.scale = take(scale, borrow.scale_src);
  } else if (format == linear::Format::int4 || format == linear::Format::nvfp4) {
    borrow.lora_up = take(lora_up, borrow.lora_up_src);
    borrow.smooth = take(smooth, borrow.smooth_src);
    if (smooth.empty()) borrow.lora_down = take(lora_down, borrow.lora_down_src);
  }
  return borrow;
}

void apply_quant_borrows(std::size_t block_offset, std::uintptr_t stage_base, std::size_t layer_intra,
                         std::size_t layer_bytes, const linear::Weight& out, std::size_t code_bytes,
                         const QuantBorrowPlan& borrow, bool codes_via_host_copy,
                         const std::shared_ptr<const Safetensors>& src_owner, Heap* heap,
                         std::vector<std::pair<std::size_t, std::size_t>>& d2h_ranges) {
  std::vector<std::pair<std::size_t, std::size_t>> excluded;
  excluded.reserve(5);
  auto add_borrow = [&](const void* dst, const ByteSource& src) {
    if (!src.file || !dst || src.bytes == 0) return;
    const std::size_t intra = reinterpret_cast<std::uintptr_t>(dst) - stage_base;
    if (heap) heap->borrow_range(block_offset + intra, src.bytes, {src_owner, src.file}, src.offset_bytes);
    excluded.push_back({intra - layer_intra, intra - layer_intra + src.bytes});
  };
  if (borrow.codes) {
    add_borrow(out.codes, borrow.code_src);
  } else if (codes_via_host_copy && out.codes && code_bytes > 0) {
    const std::size_t intra = reinterpret_cast<std::uintptr_t>(out.codes) - stage_base;
    excluded.push_back({intra - layer_intra, intra - layer_intra + code_bytes});
  }
  if (borrow.scale) add_borrow(out.scale, borrow.scale_src);
  if (borrow.lora_up) add_borrow(out.lora_up, borrow.lora_up_src);
  if (borrow.smooth) add_borrow(out.smooth_scale, borrow.smooth_src);
  if (borrow.lora_down) add_borrow(out.lora_down, borrow.lora_down_src);
  std::sort(excluded.begin(), excluded.end());
  std::size_t cursor = layer_intra;
  const std::size_t layer_end = layer_intra + layer_bytes;
  for (const auto& [lo, hi] : excluded) {
    const std::size_t abs_lo = layer_intra + lo;
    const std::size_t abs_hi = layer_intra + hi;
    if (abs_lo > cursor) d2h_ranges.push_back({cursor, abs_lo - cursor});
    cursor = std::max(cursor, abs_hi);
  }
  if (layer_end > cursor) d2h_ranges.push_back({cursor, layer_end - cursor});
}

HessianSource HessianSource::open(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  HessianSource src;
  src.root_dir = dir;
  std::error_code ec;
  if (fs::is_regular_file(dir / "manifest.json", ec) && !ec) {
    src.video_dir = dir;
  } else if (fs::is_regular_file(dir / "video/manifest.json", ec) && !ec) {
    src.video_dir = dir / "video";
    if (fs::is_regular_file(dir / "audio/manifest.json", ec) && !ec) src.audio_dir = dir / "audio";
  } else {
    throw std::runtime_error("hessians: missing manifest.json in " + dir.string() +
                             " (expected block_00.bin..block_49.bin + manifest.json, or video/manifest.json)");
  }
  for (const auto& e : hessian::read_manifest(src.video_dir))
    src.video_entries.emplace(strip_diffusion_prefix(e.name), e);
  if (!src.audio_dir.empty()) {
    for (const auto& e : hessian::read_manifest(src.audio_dir))
      src.audio_entries.emplace(strip_diffusion_prefix(e.name), e);
  }
  if (fs::is_regular_file(src.video_dir / "act_samples.safetensors", ec) && !ec)
    src.video_samples.emplace(src.video_dir / "act_samples.safetensors");
  if (!src.audio_dir.empty() && fs::is_regular_file(src.audio_dir / "act_samples.safetensors", ec) && !ec)
    src.audio_samples.emplace(src.audio_dir / "act_samples.safetensors");
  if (!src.video_samples && fs::is_regular_file(dir / "act_samples.safetensors", ec) && !ec)
    src.combined_samples.emplace(dir / "act_samples.safetensors");
  return src;
}

namespace {

std::vector<double> upper_tri_diag(std::span<const float> tri, int dim) {
  std::vector<double> diag(std::size_t(dim), 0.0);
  std::size_t off = 0;
  for (int r = 0; r < dim; ++r) {
    diag[std::size_t(r)] = std::max(static_cast<double>(tri[off]), 0.0);
    off += static_cast<std::size_t>(dim - r);
  }
  return diag;
}

const TensorView* find_sample_view(const std::optional<Safetensors>& st, const std::string& key) {
  if (!st) return nullptr;
  if (st->has(key)) return &st->at(key);
  const std::string pfx = "diffusion_model." + key;
  if (st->has(pfx)) return &st->at(pfx);
  return nullptr;
}

}

std::pair<std::vector<float>, std::vector<__nv_bfloat16>> HessianSource::load_layer(
    std::string_view layer_prefix, int expected_dim, float av_lambda, float ratio_cap,
    hessian::AvScaleMode mode) const {
  const std::string key(layer_prefix);
  const auto vit = video_entries.find(key);
  if (vit == video_entries.end())
    throw std::runtime_error("hessians: missing layer '" + key + "' in " + video_dir.string());
  if (vit->second.dim != expected_dim) {
    throw std::runtime_error("hessians: dim mismatch for '" + key + "' (got " + std::to_string(vit->second.dim) +
                             ", expected " + std::to_string(expected_dim) + ")");
  }
  std::vector<float> v_tri = hessian::load_upper_tri(video_dir, vit->second);
  const std::vector<double> diag_v = upper_tri_diag(v_tri, expected_dim);
  if (const auto ait = audio_entries.find(key); ait != audio_entries.end() && ait->second.dim == expected_dim) {
    const float lam = std::max(av_lambda, 0.0f);
    const float beta = lam / (1.0f + lam);
    const std::vector<float> a_tri = hessian::load_upper_tri(audio_dir, ait->second);
    const std::vector<double> diag_a = upper_tri_diag(a_tri, expected_dim);
    std::vector<float> blended;
    hessian::blend_audio_video_hessian(v_tri, a_tri, expected_dim, lam, blended, true);
    return {std::move(blended), hessian::build_av_act_scales(diag_v, diag_a, beta, ratio_cap, mode)};
  }
  std::vector<__nv_bfloat16> scales(static_cast<std::size_t>(expected_dim));
  for (int c = 0; c < expected_dim; ++c)
    scales[std::size_t(c)] = __float2bfloat16_rn(static_cast<float>(std::sqrt(std::max(diag_v[std::size_t(c)], 1e-12))));
  return {std::move(v_tri), std::move(scales)};
}

std::vector<__nv_bfloat16> HessianSource::load_av_act_scales(std::string_view layer_prefix, int expected_dim,
                                                             float av_lambda, float ratio_cap,
                                                             hessian::AvScaleMode mode) const {
  return load_layer(layer_prefix, expected_dim, av_lambda, ratio_cap, mode).second;
}

ActSamples HessianSource::load_act_samples(std::string_view layer_prefix, int expected_dim) const {
  const std::string key(layer_prefix);
  ActSamples out;
  auto append_view = [&](const TensorView* tv, int cap_rows) -> int {
    if (!tv || tv->dtype != Dtype::bf16 || tv->shape.size() != 2 || tv->shape[1] != expected_dim || cap_rows <= 0)
      return 0;
    const int take = std::min(static_cast<int>(tv->shape[0]), cap_rows);
    if (take <= 0) return 0;
    const std::size_t elems = std::size_t(take) * expected_dim;
    const std::size_t prev = out.rows.size();
    out.rows.resize(prev + elems);
    std::memcpy(out.rows.data() + prev, tv->data, elems * sizeof(__nv_bfloat16));
    return take;
  };
  if (const TensorView* vv = find_sample_view(video_samples, key); vv) {
    const TensorView* av = find_sample_view(audio_samples, key);
    const int v_cap = av ? (k_max_act_sample_rows / 2) : k_max_act_sample_rows;
    out.m_vid = append_view(vv, v_cap);
    if (av) out.m_aud = append_view(av, k_max_act_sample_rows - out.m_vid);
    return out;
  }
  out.m_vid = append_view(find_sample_view(combined_samples, key), k_max_act_sample_rows);
  return out;
}

ExportPrefix prepare_export_prefix(const Load& l, const H3Linears& linears, bool inspect_blocks) {
  ExportPrefix out;
  auto scan_linear = [&](const lora::Linear& lin, bool is_block_gemm) {
    const linear::Format stored = check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key);
    if (is_block_gemm || fbytes > 0 || stored != linear::Format::bf16) {
      out.max_value_bytes = std::max(out.max_value_bytes, vbytes);
      out.max_stage_bytes = std::max(out.max_stage_bytes, sbytes);
      out.max_factor_bytes = std::max(out.max_factor_bytes, fbytes);
      if (!is_block_gemm)
        out.max_ref_bf16_bytes = std::max(out.max_ref_bf16_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  };
  if (inspect_blocks) {
    for (const lora::Linear& lin : linears.block_gemms()) scan_linear(lin, true);
  }
  auto append_bf16 = [&](std::span<const lora::Linear> span) {
    for (const lora::Linear& lin : span) {
      if (l.unpruned_adaln && is_adaln_key(lin.key)) {
        const std::string rel = strip_diffusion_prefix(lin.key);
        validate_unpruned_adaln(l, rel, lin.rows);
        out.projected_adalns.push_back({rel, lin.rows});
        continue;
      }
      scan_linear(lin, false);
      out.bf16_linears.push_back(lin);
    }
  };
  append_bf16(linears.block_adalns());
  append_bf16(linears.refiner_gemms());
  scan_linear(linears.condition(), false);
  out.bf16_linears.push_back(linears.condition());
  append_bf16(linears.head_io());

  const std::vector<std::string> verbatim_rel = verbatim_non_block_rel_names();
  out.verbatim.reserve(verbatim_rel.size() + out.bf16_linears.size());
  out.specs.reserve(verbatim_rel.size() + out.bf16_linears.size() * 2 + out.projected_adalns.size() * 2 + 1);
  for (const std::string& rel : verbatim_rel) {
    if (l.unpruned_adaln && rel == "adaln_t_table") continue;
    ResolvedTensor res = resolve_tensor(l, rel);
    const TensorView& v = res.file->at(res.name);
    out.specs.push_back({std::string(root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    out.verbatim.push_back(std::move(res));
  }

  std::vector<TensorSpec> folded_bias_specs;
  for (const lora::Linear& lin : out.bf16_linears) {
    if (!lin.has_bias) continue;
    const std::string bias_rel = strip_diffusion_prefix(lin.key) + ".bias";
    if (!has_tensor(l, bias_rel)) continue;
    ResolvedTensor res = resolve_tensor(l, bias_rel);
    const TensorView& v = res.file->at(res.name);
    TensorSpec spec{std::string(root) + bias_rel, dtype_name(v.dtype), v.shape, v.bytes};
    if (lora::has_bias_entries(l.stack, lora::Apply::fold, lin.key)) {
      folded_bias_specs.push_back(std::move(spec));
      out.folded_biases.push_back({std::move(res), lin.key, v.dtype});
    } else {
      out.specs.push_back(std::move(spec));
      out.verbatim.push_back(std::move(res));
    }
  }
  out.specs.insert(out.specs.end(), std::make_move_iterator(folded_bias_specs.begin()),
                   std::make_move_iterator(folded_bias_specs.end()));
  for (const lora::Linear& lin : out.bf16_linears) {
    out.specs.push_back({"model." + lin.key + ".weight", "BF16", {lin.rows, lin.cols},
                         std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
  }
  if (l.unpruned_adaln) {
    out.specs.push_back({std::string(root) + "adaln_t_table", "F32", {curve_rows, curve_dim},
                         std::uint64_t(curve_rows) * curve_dim * sizeof(float)});
    for (const ExportProjectedAdaln& pa : out.projected_adalns) {
      out.specs.push_back({std::string(root) + pa.rel_prefix + ".weight", "BF16", {pa.rows, curve_dim},
                           std::uint64_t(pa.rows) * curve_dim * sizeof(bf16)});
      out.specs.push_back({std::string(root) + pa.rel_prefix + ".bias", "F32", {pa.rows},
                           std::uint64_t(pa.rows) * sizeof(float)});
    }
  }
  return out;
}

void write_export_prefix(Load& l, const ExportPrefix& prefix, void* d_ref_out, SafetensorsStreamWriter& writer) {
  for (const ResolvedTensor& res : prefix.verbatim) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }
  for (const ExportBiasSpec& bs : prefix.folded_biases) {
    const TensorView& v = bs.src.file->at(bs.src.name);
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
    std::vector<float> f32(count);
    read_into(*bs.src.file, bs.src.name, f32.data(), count);
    lora::fold_bias(l.stack, lora::Apply::fold, bs.lora_key, f32);
    if (bs.out_dtype == Dtype::f32) {
      writer.write_host(f32.data(), count * sizeof(float));
    } else if (bs.out_dtype == Dtype::bf16) {
      std::vector<bf16> out_bf16(count);
      for (std::size_t i = 0; i < count; ++i) out_bf16[i] = __float2bfloat16_rn(f32[i]);
      writer.write_host(out_bf16.data(), count * sizeof(bf16));
    } else if (bs.out_dtype == Dtype::f16) {
      std::vector<__half> out_f16(count);
      for (std::size_t i = 0; i < count; ++i) out_f16[i] = __float2half_rn(f32[i]);
      writer.write_host(out_f16.data(), count * sizeof(__half));
    } else {
      throw std::runtime_error(bs.src.path->string() + ": unsupported bias dtype on " + bs.src.name);
    }
  }
  std::vector<bf16> conv;
  for (const lora::Linear& lin : prefix.bf16_linears) {
    const Bf16Materialized m = materialize_bf16_linear(l, lin, d_ref_out, nullptr, conv);
    if (m.kind == Bf16Source::raw_host) writer.write_host(m.raw.ptr(), m.raw.bytes);
    else if (m.kind == Bf16Source::host_buf) writer.write_host(conv.data(), m.bytes);
    else write_dev(writer, m.dev_codes, m.bytes, l.stream);
  }
  if (l.unpruned_adaln) {
    writer.write_host(l.unpruned_adaln->table.data(), l.unpruned_adaln->table.size() * sizeof(float));
    for (const ExportProjectedAdaln& pa : prefix.projected_adalns) {
      const ProjectedAdaln proj =
          project_unpruned_adaln(*l.unpruned_adaln, l.file, l.path, std::string(l.root) + pa.rel_prefix, pa.rows);
      writer.write_host(proj.weight.data(), proj.weight.size() * sizeof(bf16));
      writer.write_host(proj.bias.data(), proj.bias.size() * sizeof(float));
    }
  }
}

std::vector<std::pair<std::string, std::string>> build_metadata(const QuantMetadataInput& in) {
  const QuantMetadataFields f = populate_quant_metadata_fields(in);
  std::vector<std::pair<std::string, std::string>> meta;
  meta.reserve(40);
  auto emit = [&](std::string key, std::string val) { meta.emplace_back(std::move(key), std::move(val)); };

  if (f.is_nvfp4) {
    emit("format", f.format);
    emit("self_contained", f.self_contained_str);
    emit("block_size", f.group_size);
    emit("scale_dtype", f.scale_dtype);
    emit("hadamard", f.hadamard);
    emit("svd_rank", f.rank);
    emit("calibration", f.calibrator);
    emit("cache_tag", f.cache_tag);
    emit("weight_scale_search", f.weight_scale_search);
    emit("act_scales", f.act_scales);
  } else {
    emit("calibrator", f.calibrator);
    emit("clip_w", f.clip_w);
    emit("damping", f.damping);
    emit("diag_gptq", f.diag_gptq);
    emit("format", f.format);
    emit("gamma", f.gamma);
    emit("group_size", f.group_size);
    emit("hadamard", f.hadamard);
    emit("iters", f.iters);
    emit("rank", f.rank);
    emit("smooth_alpha", f.smooth_alpha);
    emit("smooth_stat", f.smooth_stat);
    emit("symmetric_7", f.symmetric_7);
    if (!f.group_actorder.empty()) emit("group_actorder", f.group_actorder);
    if (!f.act_scales.empty()) emit("act_scales", f.act_scales);
    if (f.self_contained) emit("self_contained", f.self_contained_str);
  }
  if (!f.av_lambda.empty()) emit("av_lambda", f.av_lambda);
  if (!f.keep_int8_blocks.empty()) emit("keep_int8_blocks", f.keep_int8_blocks);

  emit("tela.schema", "1");
  emit("tela.version", TELA_VERSION);
  emit("tela.family", "h3");
  emit("tela.role", "dit");
  emit("tela.quant.format", f.format);
  emit("tela.quant.self_contained", f.self_contained_str);
  emit("tela.quant.group_size", f.group_size);
  emit("tela.quant.hadamard", f.hadamard);
  emit("tela.quant.rank", f.rank);
  emit("tela.quant.calibrator", f.calibrator);
  if (!f.act_scales.empty() || f.is_nvfp4) emit("tela.quant.act_scales", f.act_scales);
  if (f.is_nvfp4) {
    emit("tela.quant.scale_dtype", f.scale_dtype);
    emit("tela.quant.cache_tag", f.cache_tag);
    emit("tela.quant.weight_scale_search", f.weight_scale_search);
  } else {
    emit("tela.quant.clip_w", f.clip_w);
    emit("tela.quant.damping", f.damping);
    emit("tela.quant.diag_gptq", f.diag_gptq);
    emit("tela.quant.gamma", f.gamma);
    emit("tela.quant.iters", f.iters);
    emit("tela.quant.smooth_alpha", f.smooth_alpha);
    emit("tela.quant.smooth_stat", f.smooth_stat);
    emit("tela.quant.symmetric_7", f.symmetric_7);
    if (!f.group_actorder.empty()) emit("tela.quant.group_actorder", f.group_actorder);
  }
  if (!f.av_lambda.empty()) emit("tela.quant.av_lambda", f.av_lambda);
  if (!f.keep_int8_blocks.empty()) emit("tela.quant.keep_int8_blocks", f.keep_int8_blocks);

  emit("tela.arch.blocks", std::to_string(block_count));
  emit("tela.arch.hidden", std::to_string(hidden));
  emit("tela.arch.heads", std::to_string(heads));
  emit("tela.arch.head_dim", std::to_string(head_dim));
  emit("tela.arch.ffn", std::to_string(ffn));
  emit("tela.arch.latent_channels", std::to_string(latent_channels));
  return meta;
}

int load_quantized_blocks(quant::Format format, Model& model, Load& l, Heap& scratch,
                          const std::filesystem::path& checkpoint, bool self_contained, const W4A4LoadOptions& opts,
                          const H3Linears& linears, std::size_t effective_budget_bytes,
                          std::size_t blk_value_bytes, std::size_t blk_stage_bytes, std::size_t blk_factor_bytes,
                          std::size_t adaln_value_bytes, std::size_t adaln_stage_bytes, std::size_t adaln_factor_bytes,
                          Clock::time_point t_load_start,
                          std::size_t expected_branch_bytes, std::size_t branch_non_block_bytes) {
  QuantConfig cfg = QuantConfig::make(format, opts);
  const auto blk_gemms = linears.block_gemms();
  const auto specs = build_block_specs(blk_gemms, cfg);
  if (self_contained) {
    const auto views = inspect_layers(cfg, l.file, checkpoint, specs);
    return load_from_views(cfg, model, l, l.checkpoint_owner, checkpoint, scratch, opts, specs, views,
                           effective_budget_bytes, adaln_value_bytes, adaln_stage_bytes, adaln_factor_bytes,
                           t_load_start, cfg.is_nvfp4() ? "loaded" : "self-contained", {}, expected_branch_bytes,
                           branch_non_block_bytes);
  }
  const std::uint64_t all_blocks_mask = (std::uint64_t(1) << block_count) - 1;
  if ((cfg.keep_int8_mask & all_blocks_mask) == all_blocks_mask)
    throw std::runtime_error("keep-int8-blocks cannot keep all " + std::to_string(block_count) + " blocks in INT8");

  const auto t_cal = Clock::now();
  const bool is_image_model = !model.weights.has_audio && model.weights.head.pdd_steps > 1;
  const auto model_roots = parse::model_search_roots(opts.explicit_models_dir);
  const std::filesystem::path act_scales_path =
      cfg.use_hess ? std::filesystem::path{}
                   : quant::resolve_act_scales(opts.act_scales, checkpoint, h3_act_scales_spec(is_image_model),
                                               nullptr, model_roots);
  const CachePlan cache = resolve_cache_plan(cfg, checkpoint, l.stack, act_scales_path, opts);
  os::sweep_stale_temps(cache.path.parent_path(), cfg.tag);

  if (auto hit = try_open_cache(cfg, cache, specs); hit) {
    return load_from_views(cfg, model, l, hit->file, cache.path, scratch, opts, specs, hit->views,
                           effective_budget_bytes, adaln_value_bytes, adaln_stage_bytes, adaln_factor_bytes,
                           t_load_start, "cache hit", cache.key, expected_branch_bytes, branch_non_block_bytes);
  }

  CalibSession session(cfg, quant::layer_bounds(specs), opts.hessians_dir, act_scales_path, true);
  std::vector<TensorSpec> file_specs;
  append_layer_specs(cfg, specs, file_specs);
  SafetensorsStreamWriter writer(cache.path, file_specs,
                                 detail::build_metadata(cfg.metadata_input(false, act_scales_path, cache.schema_tag)));

  const std::size_t fold_gemm_bytes = blk_factor_bytes > 0 ? k_fold_gemm_scratch_bytes : 0;
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes,
      session.scratch_bytes(blk_value_bytes + blk_stage_bytes + blk_factor_bytes + fold_gemm_bytes),
      [&](int i, int j) {
        const quant::LinearSpec& sp = specs[std::size_t(i) * 4 + j];
        return layer_weight_bytes(sp, cfg.block_format(i), sp.rank, cfg.group_size, true);
      },
      [&](int r) {
        if (!opts.on_calibrate) log_cache_miss(cfg, cache.key, r);
        session.bind_scratch(l, scratch, blk_value_bytes, blk_stage_bytes, blk_factor_bytes);
      },
      [&](int i, int, std::size_t idx) {
        const quant::LinearSpec& sp = specs[idx];
        void* out_mem = l.alloc(layer_weight_bytes(sp, cfg.block_format(i), sp.rank, cfg.group_size, true));
        return session.run_layer(l, blk_gemms[idx], sp, static_cast<int>(idx), out_mem, writer);
      },
      [&](int i) {
        model.weights.blocks[i].format = cfg.block_format(i);
        report_progress(opts.on_calibrate, cfg.tag, "calibrating", i + 1, block_count, t_cal, cache.key, true);
      },
      false, false, expected_branch_bytes, branch_non_block_bytes);

  writer.finish();
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_cal).count();
  const double gib = double(std::filesystem::file_size(cache.path)) / double(std::size_t(1) << 30);
  log(cfg.tag, std::format("calibrated & cached (key={} · {:.2f} GiB · {:.2f} s · {})", cache.key, gib, secs,
                           cache.path.string()));
  return resident;
}

}

}
