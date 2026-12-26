#include "models/h3/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"
#include "models/h3/av_latent.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"
#include "models/h3/video_vae.h"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::h3 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

enum class OutputKind : std::uint8_t { latent, image, video };

OutputKind classify_output_kind(const fs::path& output) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(output.extension()));
  if (ext == ".safetensors") return OutputKind::latent;
  if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp") return OutputKind::image;
  if (ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".webm" || ext == ".avi") return OutputKind::video;
  throw engine::ValidationError(
      std::format("decode: unsupported output extension '{}' (expected .mp4/.mov/.mkv/.webm/.avi, .png/.jpg/.webp, or "
                  ".safetensors)",
                  ext),
      "output");
}

}

engine::DecodeSummary decode_latents(const engine::DecodeBuild& req) {
  const auto t0 = Clock::now();
  if (req.inputs.empty())
    throw engine::ValidationError("decode: at least one latent .safetensors input is required", "inputs");
  if (req.inputs.size() > av_latent::k_max_stitch_segments)
    throw engine::ValidationError(
        std::format("decode: at most {} latent segments are supported, got {}", av_latent::k_max_stitch_segments,
                    req.inputs.size()),
        "inputs");
  if (req.output.empty()) throw engine::ValidationError("decode: -o <output> is required", "output");
  if (req.inputs[0].overlap_frames >= 0)
    throw engine::ValidationError("decode: :overlap= is only valid on segments after the first", "overlap");

  const OutputKind out_kind = classify_output_kind(req.output);
  if (out_kind == OutputKind::video) engine::validate_video_encode(req.video_encode);

  std::vector<std::string_view> opt_views(req.options.begin(), req.options.end());
  model::Options opts = model::parse(opt_views);
  engine::apply_env_defaults(opts);
  opts.is_oneshot = true;
  const os::ScopedRamBudget ram_guard(opts.ram_budget_bytes, opts.has_explicit_ram_budget);

  std::vector<Safetensors> opened;
  opened.reserve(req.inputs.size());
  std::vector<av_latent::Info> probes;
  probes.reserve(req.inputs.size());
  std::vector<int> join_overlaps;
  if (req.inputs.size() > 1) join_overlaps.reserve(req.inputs.size() - 1);

  std::size_t total_input_latent_bytes = 0;
  for (std::size_t i = 0; i < req.inputs.size(); ++i) {
    engine::check_file(req.inputs[i].path, "decode");
    opened.emplace_back(req.inputs[i].path);
    const av_latent::Info info = av_latent::probe(opened.back(), "decode");
    const std::size_t v_bytes =
        std::size_t(model::latent_channels) * std::size_t(info.t) * std::size_t(info.h) * std::size_t(info.w) * sizeof(float);
    const std::size_t a_bytes =
        std::size_t(model::audio_in) * std::size_t(model::audio_streams) * std::size_t(info.audio_t) * sizeof(float);
    total_input_latent_bytes = vram::sat_add(total_input_latent_bytes, vram::sat_add(v_bytes, a_bytes));
    probes.push_back(info);
    if (i > 0) join_overlaps.push_back(req.inputs[i].overlap_frames);
  }
  av_latent::validate_stitch_headers(probes, join_overlaps, "decode");

  const bool is_still = (req.inputs.size() == 1 && probes[0].frames == 1);
  if (is_still && out_kind == OutputKind::video)
    throw engine::ValidationError("decode: 1-frame still latent requires an image output (.png/.jpg/.webp) or .safetensors",
                                  "output");
  if (!is_still && out_kind == OutputKind::image)
    throw engine::ValidationError(
        "decode: multi-frame video latent requires a video output (.mp4/.mov/.mkv/.webm/.avi) or .safetensors",
        "output");
  if (out_kind == OutputKind::video)
    engine::require_media_tool("ffmpeg", "decode -o " + parse::utf8_from_path(req.output));

  gpu::require_host_memory(total_input_latent_bytes, "h3 decode input latents");

  std::vector<av_latent::Data> segments;
  segments.reserve(opened.size());
  for (const Safetensors& st : opened) segments.push_back(av_latent::read(st, "decode"));
  opened.clear();

  av_latent::StitchResult stitched = av_latent::stitch(segments, join_overlaps);
  segments.clear();
  segments.shrink_to_fit();

  const av_latent::Info out_info = stitched.data.info;
  const bool has_audio = !stitched.data.audio.empty() && out_info.audio_t > 0;

  if (out_kind == OutputKind::latent) {
    if (!req.output.parent_path().empty()) fs::create_directories(req.output.parent_path());
    av_latent::write(req.output, stitched.data, "h3");
    const double elapsed = engine::elapsed_ms(t0);
    log("decode", std::format("saved latent {} size={}x{} frames={} segments={} audio={} ms={:.1f}",
                              parse::utf8_from_path(req.output), out_info.width(), out_info.height(), out_info.frames,
                              req.inputs.size(), has_audio ? "yes" : "no", elapsed));
    return engine::DecodeSummary{
        .path = req.output,
        .family = "h3",
        .width = out_info.width(),
        .height = out_info.height(),
        .frames = out_info.frames,
        .segments = int(req.inputs.size()),
        .overlap_frames = std::move(stitched.overlap_frames),
        .has_audio = has_audio,
        .latent_only = true,
        .decode_ms = 0.0,
        .elapsed_ms = elapsed,
    };
  }

  if (!os::has_cuda_driver())
    throw std::runtime_error(
        "decode: no CUDA driver found (use -o <out.safetensors> for CPU-only latent stitching)");

  const std::size_t stitched_bytes = (stitched.data.video.size() + stitched.data.audio.size()) * sizeof(float);
  const std::size_t audio_pcm_bytes =
      has_audio ? (std::size_t(out_info.audio_t) * 1104u * 2u * sizeof(float)) : 0;
  const std::size_t chunk_bytes = vae::Decoder::chunk_host_bytes(out_info.t, out_info.h, out_info.w);
  const std::size_t out_host_bytes =
      out_kind == OutputKind::video
          ? vram::sat_add(vram::sat_add(chunk_bytes, chunk_bytes), audio_pcm_bytes)
          : os::checked_rgb_bytes(out_info.frames, out_info.height(), out_info.width());
  gpu::require_host_memory(vram::sat_add(stitched_bytes, out_host_bytes), "h3 decode latent + RGB frames");

  const fs::path explicit_models = opts.has_explicit_models ? opts.models : fs::path{};
  model::resolve_vae_paths(opts, parse::model_search_roots(explicit_models), out_info.t == 1, true, false);

  const bool need_image_dec = (out_info.t == 1 && !opts.image_vae.empty());
  const bool need_video_dec = !need_image_dec;

  if (!req.output.parent_path().empty()) fs::create_directories(req.output.parent_path());

  engine::Decoded decoded;
  double decode_ms = 0.0;
  {
    gpu::DeviceGuard dev_guard(opts.device);
    gpu::Stream stream = gpu::Stream::create(false);
    engine::Codecs codecs(model::make_codec_paths(opts, model::CodecPathScope::decode));
    codecs.check_required(false, need_video_dec, need_image_dec, has_audio);
    ScopeGuard finish_decode{[&] { codecs.finish_decode(); }};
    Arena arena;
    std::optional<engine::VideoWriter> writer;
    if (out_kind == OutputKind::video) writer.emplace(req.output, engine::VideoWriterOptions{.encode = req.video_encode});
    const auto d0 = Clock::now();
    decoded = codecs.decode_latent(stitched.data.video, out_info.t, out_info.h, out_info.w, stitched.data.audio,
                                   has_audio ? out_info.audio_t : 0, 1.0f, arena, stream,
                                   writer ? &*writer : nullptr);
    gpu::sync_download(stream);
    decode_ms = engine::elapsed_ms(d0);
  }
  stitched.data.video.clear();
  stitched.data.video.shrink_to_fit();
  stitched.data.audio.clear();
  stitched.data.audio.shrink_to_fit();

  if (out_kind == OutputKind::image) {
    tela_outputs out{};
    out.frames = decoded.frames.data();
    out.frame_count = decoded.frame_count;
    out.width = decoded.width;
    out.height = decoded.height;
    engine::write_image(out, req.output);
  }

  const bool wrote_audio = !decoded.audio.empty() && decoded.audio_rate > 0;
  const double elapsed = engine::elapsed_ms(t0);
  log("decode", std::format("saved {} size={}x{} frames={} segments={} audio={} decode_ms={:.1f} ms={:.1f}",
                            parse::utf8_from_path(req.output), decoded.width, decoded.height, decoded.frame_count,
                            req.inputs.size(), wrote_audio ? "yes" : "no", decode_ms, elapsed));
  return engine::DecodeSummary{
      .path = req.output,
      .family = "h3",
      .width = decoded.width,
      .height = decoded.height,
      .frames = decoded.frame_count,
      .segments = int(req.inputs.size()),
      .overlap_frames = std::move(stitched.overlap_frames),
      .has_audio = wrote_audio,
      .latent_only = false,
      .decode_ms = decode_ms,
      .elapsed_ms = elapsed,
  };
}

}
