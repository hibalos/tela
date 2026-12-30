#include "models/h3/refmod.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/parse.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::refmod {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

Kind to_kind(engine::RefModKind kind) noexcept {
  if (kind == engine::RefModKind::video) return Kind::video;
  if (kind == engine::RefModKind::audio) return Kind::audio;
  return Kind::image;
}

Item encode_source(const engine::RefModSource& src, const model::Options& opts, const engine::RefModBuild& req,
                   const engine::Picture* mask_pic, engine::Codecs& codecs, Arena& arena, cudaStream_t stream) {
  const Kind kind = to_kind(src.kind);
  Item item;
  item.kind = kind, item.name = parse::utf8_from_path(src.path.stem()), item.mode = "encode";
  item.description = req.description, item.retention = std::clamp(req.retention, 0.0f, 1.0f);
  item.concept_type = req.concept_type.empty() ? (kind == Kind::audio ? "voice" : "generic") : req.concept_type;
  if (kind == Kind::image) {
    const engine::Picture pic = engine::read_picture(src.path);
    const double mp = src.short_edge > 0 ? engine::ref_short_edge_megapixels(pic.width, pic.height, src.short_edge)
                                         : src.megapixels;
    const tela_picture view{pic.rgb.data(), pic.width, pic.height, mp};
    tela_inputs in{};
    in.sheet = view.rgb, in.sheet_width = view.width, in.sheet_height = view.height;
    in.sheets = &view, in.sheet_count = 1, in.frames = 1;
    engine::Sheet encoded = codecs.encode_sheets(in, engine::geometry(in, opts.pack), arena, stream).at(0);
    item.t = 1, item.h = encoded.h, item.w = encoded.w, item.latent = std::move(encoded.latent), item.source = "image";
  } else if (kind == Kind::video) {
    const double guide_mp = (std::isfinite(src.megapixels) && src.megapixels > 0.0) ? src.megapixels
                                                                                    : opts.pack.guide_megapixels;
    const engine::ClipScale scale =
        (std::isfinite(guide_mp) && guide_mp > 0.0)
            ? engine::ClipScale{engine::ClipScaleMode::max_megapixels, 0, 0, guide_mp, "area"}
            : engine::ClipScale{};
    const engine::Clip clip = engine::read_clip(
        src.path, req.max_frames <= 0 ? 0 : engine::round_up_frames(req.max_frames), 24.0, {}, scale);
    const tela_video vid{clip.frames.data(), clip.count, clip.width, clip.height, 24.f, src.megapixels, nullptr, 0, 0, 0};
    tela_inputs in{};
    in.guides = &vid, in.guide_count = 1, in.frames = req.max_frames;
    engine::Guide encoded = codecs.encode_guides(in, engine::geometry(in, opts.pack), arena, stream).at(0);
    item.t = encoded.t, item.h = encoded.h, item.w = encoded.w, item.latent = std::move(encoded.latent), item.source = "video";
  } else {
    const engine::Pcm pcm = engine::read_pcm(src.path);
    const int use_samples = std::min(pcm.count, std::max(1, int(std::llround(req.max_seconds * double(pcm.rate)))));
    auto [latent, steps] = codecs.encode_audio_ref(pcm.samples.data(), use_samples, 2, pcm.rate, arena, stream);
    item.t = steps, item.sample_rate = k_default_sample_rate, item.latent = std::move(latent);
    item.source = "audio", item.source_shape = std::to_string(item.t);
    return item;
  }
  item.source_shape = std::to_string(item.t) + "x" + std::to_string(item.h) + "x" + std::to_string(item.w);
  if (mask_pic) apply_mask(item, mask_pic->rgb, mask_pic->width, mask_pic->height);
  return item;
}

}

engine::RefModSummary build_bundle(const engine::RefModBuild& req) {
  if (req.sources.empty()) throw std::runtime_error("refmod: at least one --ref input is required");
  if (req.sources.size() > k_max_bundle_members)
    throw std::runtime_error("refmod: at most 256 --ref inputs are supported per bundle");
  if (req.output.empty()) throw std::runtime_error("refmod: -o <name|path> is missing");
  const auto t0 = Clock::now();
  std::vector<std::string_view> option_views(req.options.begin(), req.options.end());
  model::Options opts = model::parse(option_views);
  engine::apply_env_defaults(opts);
  const fs::path explicit_models = opts.has_explicit_models ? opts.models : fs::path{};
  model::resolve_vae_paths(opts, parse::model_search_roots(explicit_models), false);

  const fs::path out_path = resolve_save_path(req.output, parse::writable_models_dir(explicit_models));
  bool need_video = false, need_audio = false;
  for (const engine::RefModSource& src : req.sources) {
    engine::check_file(src.path, "ref");
    (src.kind == engine::RefModKind::audio ? need_audio : need_video) = true;
  }
  std::optional<engine::Picture> mask_pic;
  if (!req.mask.empty()) {
    engine::check_file(req.mask, "mask");
    mask_pic = engine::read_picture(req.mask);
  }

  require_free_vram(opts.device);
  verify_device_select(cudaSetDevice(opts.device), opts.device, "cudaSetDevice", __FILE__, __LINE__);
  gpu::Stream stream = gpu::Stream::create(false);

  engine::Codecs codecs(model::make_codec_paths(opts, model::CodecPathScope::refmod));
  codecs.check_required(need_video, false, false, need_audio);

  Arena arena;
  std::vector<Item> items;
  items.reserve(req.sources.size());
  int total_tokens = 0;
  for (const engine::RefModSource& src : req.sources) {
    Item item = encode_source(src, opts, req, mask_pic ? &*mask_pic : nullptr, codecs, arena, stream);
    if (req.sources.size() == 1 && !req.name.empty()) item.name = req.name;
    total_tokens += item.token_count();
    items.push_back(std::move(item));
  }
  gpu::sync_download(stream);

  const std::string bundle_name = req.name.empty() ? parse::utf8_from_path(out_path.stem()) : req.name;
  save(out_path, items, bundle_name, req.dtype);
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  const int fmt = items.size() == 1 ? 4 : 5;
  log("refmod", std::format("saved {} format=v{} items={} tokens={} dtype={} ms={:.1f}",
                            parse::utf8_from_path(out_path), fmt, items.size(), total_tokens, dtype_name(req.dtype),
                            elapsed_ms));
  return {out_path, fmt, int(items.size()), total_tokens, req.dtype, elapsed_ms};
}

}
