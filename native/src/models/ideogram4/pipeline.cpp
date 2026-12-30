#include "models/ideogram4/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "models/common/codec_retain.h"
#include "models/common/sampler.h"
#include "text/tokenizer.h"
#include "gpu/memory_plan.h"
#include "models/ideogram4/config.h"
#include "models/ideogram4/dit.h"
#include "models/ideogram4/kernels/ops.h"
#include "models/ideogram4/options.h"
#include "models/ideogram4/preview.h"
#include "models/ideogram4/snapback.h"
#include "models/ideogram4/vae.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::ideogram4 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

struct RefView {
  const std::uint8_t* rgb = nullptr;
  int width = 0;
  int height = 0;
};

std::vector<RefView> collect_refs(const tela_inputs& in) {
  std::vector<RefView> refs;
  if (in.sheets && in.sheet_count > 0) {
    refs.reserve(static_cast<std::size_t>(in.sheet_count));
    for (int i = 0; i < in.sheet_count; ++i) {
      const tela_picture& p = in.sheets[i];
      if (!p.rgb || p.width <= 0 || p.height <= 0) {
        throw parse::ValidationError("ideogram4: reference image " + std::to_string(i + 1) + " is empty or invalid");
      }
      refs.push_back({p.rgb, p.width, p.height});
    }
  } else if (in.sheet && in.sheet_width > 0 && in.sheet_height > 0) {
    refs.push_back({in.sheet, in.sheet_width, in.sheet_height});
  }
  return refs;
}

text_encoder::WeightPrecision resolve_text_precision(const fs::path& te_path, const Options& opts) {
  if (opts.has_explicit_text_precision) return opts.text_precision;
  const Safetensors st(te_path);
  if (text_encoder::is_nvfp4_checkpoint(st)) return text_encoder::WeightPrecision::nvfp4;
  if (text_encoder::is_w4a8_checkpoint(st)) return text_encoder::WeightPrecision::w4a8;
  if (text_encoder::is_bf16_checkpoint(st)) return text_encoder::WeightPrecision::bf16;
  return text_encoder::WeightPrecision::int8;
}

bool lora_files_equal(std::span<const lora::File> a, std::span<const lora::File> b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

std::vector<__nv_bfloat16> interleave_taps_channel_major(const std::vector<__nv_bfloat16>& stacked, int num_taps,
                                                         int l_text, int hidden) {
  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(l_text) * static_cast<std::size_t>(hidden) *
                                 static_cast<std::size_t>(num_taps));
  const std::size_t tap_stride = static_cast<std::size_t>(l_text) * static_cast<std::size_t>(hidden);
  const std::size_t out_row = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(num_taps);
  for (int t = 0; t < num_taps; ++t) {
    const __nv_bfloat16* tap_src = stacked.data() + static_cast<std::size_t>(t) * tap_stride;
    for (int l = 0; l < l_text; ++l) {
      const __nv_bfloat16* s_row = tap_src + static_cast<std::size_t>(l) * static_cast<std::size_t>(hidden);
      __nv_bfloat16* d_row = out.data() + static_cast<std::size_t>(l) * out_row;
      for (int h = 0; h < hidden; ++h) {
        d_row[static_cast<std::size_t>(h) * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(t)] = s_row[h];
      }
    }
  }
  return out;
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path vae_path;
  fs::path te_path;
  fs::path tok_path;
  fs::path spill_dir;
  ArchConfig arch{};
  text_encoder::Config te_cfg{};
  linear::Format target_format = linear::Format::bf16;
  text_encoder::WeightPrecision te_precision = text_encoder::WeightPrecision::int8;
  std::vector<lora::File> loras;
  Options opts{};
  std::size_t vram_budget_bytes = 0;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool is_oneshot = false;
  bool is_decode = true;
  bool preload_aux = false;
};

class Ideogram4Pipeline final : public engine::Pipeline {
 public:
  Ideogram4Pipeline() = default;
  ~Ideogram4Pipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override { return probe_model_spec(arch_); }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "ideogram4";
    m.model = ckpt_path_.empty() ? "ideogram4" : parse::utf8_from_path(ckpt_path_.filename());
    m.quant = (target_format_ == linear::Format::int8) ? "int8" : "bf16";
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.vram_bytes() + (text_enc_ ? text_encoder::vram_bytes(*text_enc_) : 0);
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    st.has_aux_stages = true;
    st.preload_requested = preload_aux_;
    st.aux_resident = (text_enc_ != nullptr);
    st.aux_tier = text_enc_ ? text_encoder::host_tier(*text_enc_) : os::HostTier::none;
    st.host_resident_bytes =
        dit_.host_shadow_bytes() + (text_enc_ ? text_encoder::host_allocated_bytes(*text_enc_) : 0);
    st.spill_bytes = dit_.spill_bytes() + (text_enc_ ? text_encoder::host_spill_bytes(*text_enc_) : 0);
    st.aux_evictions = aux_evictions_;
    st.heap_parks = heap_parks_;
    st.degraded_reason = degraded_reason_;
    return st;
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;

    validate(base);

    ConfigurePlan plan;
    plan.device = base.device;
    plan.ckpt_path = base.checkpoint;
    plan.opts = parse(base);
    plan.vae_path = resolve_vae_path(base, plan.opts);
    plan.te_path = resolve_text_encoder_path(base, plan.opts);
    plan.tok_path = resolve_tokenizer_path(base);
    plan.spill_dir = base.has_explicit_spill_dir ? base.spill_dir : parse::default_spill_dir();
    plan.vram_budget_bytes = base.vram_budget_bytes;
    plan.cuda_graph = base.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.is_oneshot = base.is_oneshot;
    plan.is_decode = base.is_decode;
    plan.preload_aux = base.is_preload_codecs;
    plan.loras = base.loras;

    if (plan.ckpt_path.empty()) throw parse::ValidationError("ideogram4: checkpoint path is empty", "checkpoint");
    if (plan.vae_path.empty())
      throw parse::ValidationError("ideogram4: Flux.2 VAE not found (pass --vae <path>)", "vae");
    if (plan.te_path.empty())
      throw parse::ValidationError("ideogram4: Qwen3-VL-8B text encoder not found (pass --text-encoder <path>)",
                                   "text-encoder");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt) {
      throw parse::ValidationError(parse::utf8_from_path(plan.ckpt_path) + ": not an Ideogram 4.6 checkpoint",
                                   "checkpoint");
    }
    plan.arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan.arch, plan.opts);
    plan.te_precision = resolve_text_precision(plan.te_path, plan.opts);

    {
      const Safetensors vae_st(plan.vae_path);
      (void)flux2_vae::Config::probe(vae_st);
    }
    {
      const Safetensors te_st(plan.te_path);
      if (!text_encoder::is_qwen3vl_checkpoint(te_st)) {
        throw parse::ValidationError(parse::utf8_from_path(plan.te_path) + ": not a Qwen3-VL checkpoint",
                                     "text-encoder");
      }
      const text_encoder::Config te_cfg = text_encoder::Config::load(te_st);
      plan.te_cfg = te_cfg;
      constexpr int k_tap_count = static_cast<int>(k_qwen3vl_tap_layers.size());
      if (te_cfg.hidden * k_tap_count != plan.arch.llm_features_dim) {
        throw parse::ValidationError(
            std::format("ideogram4: text encoder hidden {} * {} taps != DiT llm_features_dim {}", te_cfg.hidden,
                        k_tap_count, plan.arch.llm_features_dim),
            "text-encoder");
      }
      if (te_cfg.layers <= k_qwen3vl_tap_layers.back()) {
        throw parse::ValidationError(
            std::format("ideogram4: text encoder has {} layers, need > {}", te_cfg.layers, k_qwen3vl_tap_layers.back()),
            "text-encoder");
      }
    }

    if (configured_ && plan.device == device_ && plan.ckpt_path == ckpt_path_ && plan.vae_path == vae_path_ &&
        plan.te_path == te_path_ && plan.tok_path == tok_path_ && plan.arch == arch_ &&
        plan.target_format == target_format_ && plan.te_precision == te_precision_ &&
        lora_files_equal(plan.loras, loras_)) {
      plan.action = (plan.vram_budget_bytes == vram_budget_bytes_) ? WeightAction::keep : WeightAction::rebudget;
    } else {
      plan.action = WeightAction::reload;
    }

    gpu::DeviceGuard dg(plan.device);
    if (plan.action == WeightAction::keep) {
      opts_ = plan.opts;
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      is_decode_ = plan.is_decode;
      preload_aux_ = plan.preload_aux;
      spill_dir_ = plan.spill_dir;
      if (is_oneshot_) {
        text_enc_.reset();
        degraded_reason_ = "";
      } else if (text_enc_) {
        text_encoder::set_vram_cache(*text_enc_, true);
      }
      return;
    }

    if (plan.action == WeightAction::rebudget) {
      const bool tighter_budget =
          (plan.vram_budget_bytes > 0) && (vram_budget_bytes_ == 0 || plan.vram_budget_bytes < vram_budget_bytes_);
      if (text_enc_ && (plan.is_oneshot || tighter_budget)) text_encoder::release_vram(*text_enc_);
      if (dit_.is_loaded()) {
        if (dit_.is_parked()) {
          dit_.set_vram_budget(plan.vram_budget_bytes);
        } else {
          const std::size_t peer_vram = vram::sat_sub(vram_mapped_bytes(), dit_.vram_mapped_bytes());
          dit_.rebudget(plan.vram_budget_bytes, stream, peer_vram);
        }
      }
      if (plan.is_oneshot) {
        text_enc_.reset();
        degraded_reason_ = "";
      } else if (text_enc_) {
        text_encoder::set_vram_cache(*text_enc_, true);
        text_encoder::set_vram_budget(*text_enc_, plan.vram_budget_bytes);
      }
      vram_budget_bytes_ = plan.vram_budget_bytes;
      opts_ = plan.opts;
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      is_decode_ = plan.is_decode;
      preload_aux_ = plan.preload_aux;
      spill_dir_ = plan.spill_dir;
      return;
    }

    release_vram_impl();
    configured_ = false;
    bool committed = false;
    ScopeGuard rollback([&] {
      if (!committed) {
        release_vram_impl();
        configured_ = false;
      }
    });

    device_ = plan.device;
    dit_.set_device(device_);
    vae_.set_device(device_);
    dit_.set_cancel_flag(cancel_flag_);
    vae_.set_cancel_flag(cancel_flag_);

    const std::size_t usable = vram::usable_bytes(device_, 0, plan.vram_budget_bytes);
    const std::size_t est_dit = Ideogram4Dit::estimate_vram_bytes(plan.arch, plan.target_format);
    const std::size_t te_est =
        text_encoder::estimate_vram_bytes(plan.te_precision, 512, 0, 0, plan.vram_budget_bytes, false, plan.te_cfg);
    const bool eager_dit = !plan.is_oneshot && usable >= vram::sat_add(est_dit, te_est);
    if (eager_dit) {
      dit_.load(dit_st, plan.arch, plan.target_format, plan.loras, plan.vram_budget_bytes, plan.spill_dir, stream);
    }

    ckpt_path_ = std::move(plan.ckpt_path);
    vae_path_ = std::move(plan.vae_path);
    te_path_ = std::move(plan.te_path);
    tok_path_ = std::move(plan.tok_path);
    spill_dir_ = std::move(plan.spill_dir);
    gpu_name_ = gpu::device_name(device_);
    cc_ = profile.facts.cc;
    arch_ = plan.arch;
    target_format_ = plan.target_format;
    te_precision_ = plan.te_precision;
    loras_ = std::move(plan.loras);
    opts_ = plan.opts;
    vram_budget_bytes_ = plan.vram_budget_bytes;
    cuda_graph_ = plan.cuda_graph;
    is_oneshot_ = plan.is_oneshot;
    is_decode_ = plan.is_decode;
    preload_aux_ = plan.preload_aux;
    degraded_reason_ = "";
    configured_ = true;
    committed = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!configured_) throw std::runtime_error("ideogram4: pipeline is not configured");
    gpu::DeviceGuard dg(device_);
    throw_if_cancelled(cancel_flag_);

    if (in.cfg_scale > 1.0f) {
      throw parse::ValidationError("ideogram4: model is CFG-free (--cfg > 1 is not supported)", "cfg");
    }
    if (in.prompt_neg && in.prompt_neg[0] != '\0') {
      throw parse::ValidationError("ideogram4: model is CFG-free (--prompt-neg is not supported)", "prompt-neg");
    }

    const std::string raw_prompt = in.prompt ? in.prompt : "";
    const std::vector<RefView> refs = collect_refs(in);
    if (!refs.empty() && !arch_.has_ref_cond) {
      throw parse::ValidationError("ideogram4: checkpoint has no ref_latent_proj; reference images are not supported");
    }

    const CanvasState canvas = prepare_canvas(opts_, in.width, in.height);
    const bool has_mask = canvas.active && !canvas.orig_mask.empty();

    int gen_w = in.width;
    int gen_h = in.height;
    std::optional<std::pair<int, int>> output_size;
    if (canvas.active) {
      gen_w = canvas.render_w;
      gen_h = canvas.render_h;
    } else if (gen_w == 0 && gen_h == 0) {
      if (!refs.empty()) {
        output_size = {refs[0].width, refs[0].height};
        const auto snapped = snap_reference_size(refs[0].width, refs[0].height);
        gen_w = snapped.first;
        gen_h = snapped.second;
      } else {
        gen_w = 1024;
        gen_h = 1024;
      }
    } else if (gen_w <= 0 || gen_h <= 0) {
      throw parse::ValidationError("ideogram4: both width and height must be positive (or both 0 for reference auto-size)");
    }

    if ((gen_w % k_spatial_multiple) != 0 || (gen_h % k_spatial_multiple) != 0) {
      throw parse::ValidationError(
          std::format("ideogram4: width ({}) and height ({}) must be multiples of {}", gen_w, gen_h, k_spatial_multiple));
    }
    check_image_size("output image", gen_w, gen_h);

    std::vector<std::pair<int, int>> snapped_ref_sizes;
    std::vector<std::pair<int, int>> ref_grids;
    int total_ref_tokens = 0;
    snapped_ref_sizes.reserve(refs.size());
    ref_grids.reserve(refs.size());
    for (std::size_t i = 0; i < refs.size(); ++i) {
      const auto [rw, rh] = snap_reference_size(refs[i].width, refs[i].height);
      check_image_size("snapped reference image " + std::to_string(i + 1), rw, rh);
      const int gw = rw / k_ref_spatial_multiple;
      const int gh = rh / k_ref_spatial_multiple;
      total_ref_tokens += gh * gw;
      snapped_ref_sizes.push_back({rw, rh});
      ref_grids.push_back({gh, gw});
    }
    if (total_ref_tokens > k_max_ref_tokens) {
      throw parse::ValidationError(
          std::format("ideogram4: reference images require {} tokens (max {})", total_ref_tokens, k_max_ref_tokens));
    }

    const int final_w = canvas.active ? canvas.width : (output_size ? output_size->first : gen_w);
    const int final_h = canvas.active ? canvas.height : (output_size ? output_size->second : gen_h);
    const int grid_h = gen_h / k_spatial_multiple;
    const int grid_w = gen_w / k_spatial_multiple;
    const int l_img = grid_h * grid_w;

    const std::vector<float> schedule = logit_normal_schedule(gen_h, gen_w, opts_.steps);
    std::vector<float> base_sigmas(schedule.size());
    for (std::size_t k = 0; k < schedule.size(); ++k) {
      base_sigmas[k] = 1.f - schedule[schedule.size() - 1 - k];
    }
    const bool partial_denoise = canvas.active && opts_.denoise < 1.f - 1e-6f;
    const std::vector<float> active_sigmas =
        partial_denoise ? engine::inpaint::denoise_sigmas(base_sigmas, opts_.denoise) : base_sigmas;
    const int steps = static_cast<int>(active_sigmas.size()) - 1;
    std::vector<float> step_ts(static_cast<std::size_t>(steps));
    std::vector<float> step_t_next(static_cast<std::size_t>(steps));
    std::vector<float> step_deltas(static_cast<std::size_t>(steps));
    for (int s = 0; s < steps; ++s) {
      const float t_val = partial_denoise ? (1.f - active_sigmas[static_cast<std::size_t>(s)])
                                          : schedule[static_cast<std::size_t>(steps - s)];
      const float s_val = partial_denoise ? (1.f - active_sigmas[static_cast<std::size_t>(s + 1)])
                                          : schedule[static_cast<std::size_t>(steps - 1 - s)];
      step_ts[static_cast<std::size_t>(s)] = t_val;
      step_t_next[static_cast<std::size_t>(s)] = s_val;
      step_deltas[static_cast<std::size_t>(s)] = s_val - t_val;
    }

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] { peak_vram = std::max(peak_vram, engine::current_vram_used_bytes(device_)); };

    engine::ProgressMeta pm{
        .gpu_name = gpu_name_.empty() ? nullptr : gpu_name_.c_str(),
        .quant = (target_format_ == linear::Format::int8) ? "INT8" : "BF16",
        .cc = cc_,
        .resident_blocks = dit_.is_loaded() ? dit_.resident_blocks() : arch_.num_layers,
        .total_blocks = arch_.num_layers,
        .vram_budget = vram_budget_bytes_,
    };
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps, 0, arch_.num_layers, final_w, final_h, 1, pm);

    const auto t_enc0 = Clock::now();
    int l_text = 0;
    std::vector<__nv_bfloat16> llm_features_host;
    std::vector<float> canvas_clean_host;
    std::vector<float> canvas_mask_host;
    Arena ref_tokens_arena;
    {
      perf::Range nvtx_encode("encode");
      if (!text_enc_) {
        text_encoder::OpenOptions te_opts{};
        te_opts.precision = te_precision_;
        te_opts.allow_pin = !is_oneshot_;
        te_opts.load_vision = false;
        te_opts.vram_budget_bytes = vram_budget_bytes_;
        te_opts.spill_dir = spill_dir_;
        te_opts.peer_host_need_bytes = dit_.host_shadow_bytes();
        te_opts.allow_vram_cache = !is_oneshot_;
        text_enc_ = text_encoder::open(te_path_, tok_path_, te_opts);
      }

      const std::string formatted = format_prompt(raw_prompt, !refs.empty());
      const std::vector<std::int32_t> token_ids = text_encoder::tokenizer(*text_enc_).encode(formatted, true);
      if (token_ids.empty()) {
        throw parse::ValidationError("ideogram4: formatted prompt produced zero tokens");
      }
      if (static_cast<int>(token_ids.size()) > k_max_text_tokens) {
        throw parse::ValidationError(
            std::format("ideogram4: prompt tokenized to {} tokens (max {})", token_ids.size(), k_max_text_tokens));
      }
      l_text = static_cast<int>(token_ids.size());

      const std::size_t text_need = text_encoder::estimate_vram_bytes(
          te_precision_, l_text, 0, 0, vram_budget_bytes_, false, text_encoder::config(*text_enc_));
      if (is_oneshot_ && dit_.is_loaded()) {
        dit_.release_vram();
      } else {
        prepare_stage_vram(Stage::text, text_need, stream);
      }
      text_encoder::set_vram_budget(*text_enc_, remaining_budget_for(Stage::text));

      text_encoder::TapBatch tap_batch{};
      tap_batch.ids = token_ids;
      tap_batch.tap_layers = k_qwen3vl_tap_layers;
      tap_batch.apply_final_norm_on_last = false;
      const std::vector<__nv_bfloat16> tapped_stacked = text_encoder::encode_taps(*text_enc_, tap_batch, stream);
      sample_peak();
      text_encoder::release_scratch(*text_enc_);
      if (is_oneshot_) {
        text_enc_.reset();
        degraded_reason_ = "";
      } else {
        const std::size_t te_ram = text_encoder::host_allocated_bytes(*text_enc_);
        const std::size_t peer_ram = dit_.host_shadow_bytes();
        const std::size_t extra_ram =
            (te_ram > 0) ? peer_ram : vram::sat_add(text_encoder::estimate_host_bytes(te_path_, te_precision_), peer_ram);
        os::HostBudget hb = cuda::probe_host_budget(device_);
        if (hb.total_bytes > 0) {
          const std::size_t k_hyst = std::min(std::size_t(256) << 20, os::host_reserve_bytes(hb.total_bytes) / 2);
          hb.avail_bytes = vram::sat_add(hb.avail_bytes, k_hyst);
        }
        const std::size_t usable_vram = stage_usable_bytes(Stage::text);
        const vram::CodecRetain retain =
            vram::eval_codec_retention(extra_ram, hb, usable_vram, text_need, preload_aux_, false);
        switch (retain) {
          case vram::CodecRetain::keep:
            degraded_reason_ = "";
            break;
          case vram::CodecRetain::oneshot:
            text_enc_.reset();
            degraded_reason_ = "";
            break;
          case vram::CodecRetain::vram_tight:
            text_enc_.reset();
            ++aux_evictions_;
            perf::state().record_text_eviction();
            degraded_reason_ = "vram_tight";
            break;
          case vram::CodecRetain::host_ram_insufficient:
            text_enc_.reset();
            ++aux_evictions_;
            perf::state().record_text_eviction();
            degraded_reason_ = "host_ram_insufficient";
            break;
        }
      }

      constexpr int k_tap_count = static_cast<int>(k_qwen3vl_tap_layers.size());
      const int te_hidden = arch_.llm_features_dim / k_tap_count;
      llm_features_host = interleave_taps_channel_major(tapped_stacked, k_tap_count, l_text, te_hidden);

      if (!refs.empty() || canvas.active) {
        throw_if_cancelled(cancel_flag_);
        int max_enc_w = canvas.active ? gen_w : 0;
        int max_enc_h = canvas.active ? gen_h : 0;
        for (const auto& [rw, rh] : snapped_ref_sizes) {
          max_enc_w = std::max(max_enc_w, rw);
          max_enc_h = std::max(max_enc_h, rh);
        }
        prepare_stage_vram(Stage::vae_encode, flux2_vae::AutoEncoder::encode_working_bytes(max_enc_h, max_enc_w), stream);
        const Safetensors vae_st(vae_path_);
        vae_.load_encoder(vae_st, stream);
        ScopeGuard release_vae_enc([&] { vae_.release_encoder(); });
        const std::size_t enc_cap = remaining_budget_for(Stage::vae_encode);

        if (!refs.empty()) {
          Arena norm_stats_arena;
          norm_stats_arena.resize(2u * k_latent_shift.size() * sizeof(float));
          auto* shift_dev = reinterpret_cast<float*>(norm_stats_arena.at(0));
          auto* scale_dev = shift_dev + k_latent_shift.size();
          {
            gpu::StreamSyncGuard sg(stream);
            CUDA_CHECK(cudaMemcpyAsync(shift_dev, k_latent_shift.data(), k_latent_shift.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(scale_dev, k_latent_scale.data(), k_latent_scale.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
          }

          ref_tokens_arena.resize(static_cast<std::size_t>(total_ref_tokens) *
                                  static_cast<std::size_t>(arch_.ref_in_channels) * sizeof(__nv_bfloat16));
          auto* ref_dst = reinterpret_cast<__nv_bfloat16*>(ref_tokens_arena.at(0));

          Arena lat_tmp;
          int token_cursor = 0;
          for (std::size_t i = 0; i < refs.size(); ++i) {
            throw_if_cancelled(cancel_flag_);
            const auto [rw, rh] = snapped_ref_sizes[i];
            std::vector<std::uint8_t> resized;
            const std::uint8_t* src_rgb = refs[i].rgb;
            if (refs[i].width != rw || refs[i].height != rh) {
              resized = resize_rgb_bicubic(refs[i].rgb, refs[i].width, refs[i].height, rw, rh);
              src_rgb = resized.data();
            }
            const int ae_ch = arch_.ae_channels();
            const int lat_h = rh / k_ae_scale_factor;
            const int lat_w = rw / k_ae_scale_factor;
            const std::vector<float> z_host = vae_.encode(src_rgb, rh, rw, enc_cap, stream);
            const std::size_t lat_bytes = z_host.size() * sizeof(float);
            if (lat_bytes > lat_tmp.capacity()) lat_tmp.resize(lat_bytes);
            auto* z_chw = reinterpret_cast<float*>(lat_tmp.at(0));
            {
              gpu::StreamSyncGuard sg(stream);
              CUDA_CHECK(cudaMemcpyAsync(z_chw, z_host.data(), lat_bytes, cudaMemcpyHostToDevice, stream));
            }
            kernels::ref_latent_norm_patchify(z_chw, shift_dev, scale_dev,
                                              ref_dst + static_cast<std::size_t>(token_cursor) * arch_.ref_in_channels,
                                              lat_h, lat_w, ae_ch, stream);
            token_cursor += ref_grids[i].first * ref_grids[i].second;
          }
          gpu::sync_setup(stream);
        }

        if (canvas.active) {
          throw_if_cancelled(cancel_flag_);
          const std::uint8_t* canvas_rgb = canvas.crop_plan.active ? canvas.render_rgb.data() : canvas.orig_rgb.data();
          const std::vector<float> z_chw = vae_.encode(canvas_rgb, gen_h, gen_w, enc_cap, stream);
          canvas_clean_host = norm_patchify_2x2(z_chw, grid_h, grid_w, arch_.ae_channels());
          if (has_mask) {
            const std::span<const float> active_mask =
                canvas.crop_plan.active ? std::span<const float>(canvas.render_mask)
                                        : std::span<const float>(canvas.orig_mask);
            const engine::inpaint::MaskGrid grid{
                .latent_channels = 1,
                .spatial_stride = k_ae_scale_factor,
                .spatial_multiple = k_spatial_multiple,
                .temporal_stride = 1,
                .reduce = engine::inpaint::Reduce::mean,
            };
            const std::vector<float> mask_ae = engine::inpaint::reduce_mask_to_latent(active_mask, 1, gen_h, gen_w, grid);
            canvas_mask_host = patchify_mask_2x2(mask_ae, grid_h, grid_w, arch_.ae_channels());
          }
        }
        sample_peak();
      }
    }

    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    pm.stage_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, steps, 0, arch_.num_layers, final_w, final_h, 1, pm);

    throw_if_cancelled(cancel_flag_);
    const auto t_pack0 = Clock::now();
    const int l_total = l_text + total_ref_tokens + l_img;
    const std::size_t z_elems = static_cast<std::size_t>(l_img) * static_cast<std::size_t>(arch_.in_channels);
    Bump sample_meas = Bump::measure();
    (void)sample_meas.alloc<__nv_bfloat16>(z_elems);
    if (canvas.active) (void)sample_meas.alloc<float>(z_elems);
    if (has_mask) {
      (void)sample_meas.alloc<float>(z_elems);
      (void)sample_meas.alloc<float>(z_elems);
    }
    const std::size_t sample_extra = vram::sat_add(z_elems * sizeof(float), sample_meas.bytes());
    const std::size_t local_dit_vram = vram::sat_add(sample_extra, ref_tokens_arena.capacity());
    const std::size_t dit_need = vram::sat_add(
        dit_.is_loaded() ? dit_.full_vram_bytes(l_total) : Ideogram4Dit::estimate_vram_bytes(arch_, target_format_, l_total),
        local_dit_vram);
    prepare_stage_vram(Stage::dit, dit_need, stream);
    const std::size_t dit_peer =
        vram::sat_add(vram::sat_sub(vram_mapped_bytes(), dit_.vram_mapped_bytes()), local_dit_vram);
    if (!dit_.is_loaded()) {
      auto dit_st = std::make_shared<const Safetensors>(ckpt_path_);
      dit_.load(dit_st, arch_, target_format_, loras_, vram_budget_bytes_, spill_dir_, stream, dit_peer);
    } else {
      dit_.rebudget(vram_budget_bytes_, stream, dit_peer, l_total);
    }

    CondSpec cond{};
    cond.llm_features_host = llm_features_host.data();
    cond.l_text = l_text;
    cond.ref_tokens_dev = refs.empty() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(ref_tokens_arena.at(0));
    cond.l_ref = total_ref_tokens;
    cond.ref_grids = ref_grids;
    cond.grid_h = grid_h;
    cond.grid_w = grid_w;
    Arena z_arena;
    Arena sample_arena;
    ScopeGuard cleanup_dit_scratch([&] {
      gpu::drain_teardown(stream);
      dit_.release_scratch();
    });
    dit_.prepare_conditioning(cond, stream);
    dit_.prepare_timesteps(step_ts, stream);
    ref_tokens_arena.release();
    res.pack_ms = elapsed_ms(t_pack0);

    const int resident_blocks = dit_.resident_blocks();
    pm.resident_blocks = resident_blocks;
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps, 0, arch_.num_layers, final_w, final_h, 1, pm);

    z_arena.resize(z_elems * sizeof(float));
    sample_arena.resize(sample_meas.bytes());
    auto* z_dev = reinterpret_cast<float*>(z_arena.at(0));
    Bump sb = Bump::over(sample_arena.at(0), sample_arena.capacity());
    auto* v_dev = sb.alloc<__nv_bfloat16>(z_elems);
    float* clean_dev = canvas.active ? sb.alloc<float>(z_elems) : nullptr;
    float* noise_dev = has_mask ? sb.alloc<float>(z_elems) : nullptr;
    float* mask_dev = has_mask ? sb.alloc<float>(z_elems) : nullptr;

    if (canvas.active) {
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(clean_dev, canvas_clean_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
        if (has_mask) {
          CUDA_CHECK(cudaMemcpyAsync(mask_dev, canvas_mask_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice,
                                     stream));
        }
      }
      const float t0 = step_ts[0];
      if (has_mask) {
        kernels::fill_normal_philox(noise_dev, z_elems, in.seed, stream);
        model::steps::linear(z_dev, clean_dev, nullptr, nullptr, noise_dev, z_elems, {0.f, t0, 0.f, 0.f, 1.f - t0},
                             stream);
      } else {
        kernels::fill_normal_philox(z_dev, z_elems, in.seed, stream);
        model::steps::linear(z_dev, clean_dev, nullptr, nullptr, nullptr, z_elems, {1.f - t0, t0, 0.f, 0.f, 0.f}, stream);
      }
    } else {
      kernels::fill_normal_philox(z_dev, z_elems, in.seed, stream);
    }

    const std::span<const float> active_mask_px =
        canvas.crop_plan.active ? std::span<const float>(canvas.render_mask) : std::span<const float>(canvas.orig_mask);
    const bool diff_diffusion =
        has_mask && (opts_.diff_diffusion == engine::DiffDiffusion::on ||
                     (opts_.diff_diffusion == engine::DiffDiffusion::auto_ &&
                      engine::inpaint::has_soft_mask(active_mask_px)));

    const auto t_sample0 = Clock::now();
    res.step_ms.reserve(static_cast<std::size_t>(steps));
    gpu::Event step_done = gpu::Event::create();
    std::vector<float> x0_z, x0_v, x0_latent;
    std::vector<__nv_bfloat16> x0_v_raw;
    std::vector<std::uint8_t> x0_rgb;
    for (int s = 0; s < steps; ++s) {
      throw_if_cancelled(cancel_flag_);
      const auto t_s0 = Clock::now();
      {
        perf::Range nvtx_step("dit_step");
        dit_.evaluate_step(s, z_dev, v_dev, cuda_graph_, stream);
        kernels::euler_step_f32(z_dev, v_dev, step_deltas[static_cast<std::size_t>(s)], z_elems, stream);
        if (has_mask) {
          const float thr_out = model::diff_threshold_for_step(active_sigmas, s, diff_diffusion, true);
          if (s + 1 < steps) {
            model::steps::mask_input(z_dev, noise_dev, clean_dev, mask_dev, z_dev, z_elems, z_elems,
                                     step_t_next[static_cast<std::size_t>(s)], 1.f, stream, thr_out);
          } else {
            model::steps::mask_output(clean_dev, mask_dev, z_dev, z_elems, stream, thr_out, z_elems);
          }
        }
        step_done.record(stream);
        gpu::sync_diagnostic(step_done);
      }
      const double ms = elapsed_ms(t_s0);
      res.step_ms.push_back(ms);
      sample_peak();
      pm.stage_ms = ms;
      engine::ProgressMeta step_pm = pm;
      if (fn && opts_.has_step_preview) {
        x0_z.resize(z_elems);
        x0_v.resize(z_elems);
        x0_v_raw.resize(z_elems);
        {
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(x0_z.data(), z_dev, z_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(x0_v_raw.data(), v_dev, z_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                                     stream));
          gpu::sync_download(stream);
          sg.dismiss();
        }
        std::transform(x0_v_raw.begin(), x0_v_raw.end(), x0_v.begin(),
                       [](__nv_bfloat16 h) { return __bfloat162float(h); });
        const int latent_h = grid_h * k_patch_size;
        const int latent_w = grid_w * k_patch_size;
        denoised_latent_2x2(x0_z, x0_v, 1.f - step_t_next[static_cast<std::size_t>(s)], grid_h, grid_w,
                            arch_.ae_channels(), x0_latent);
        if (arch_.ae_channels() == k_preview_latent_channels) {
          project_preview_rgb(x0_latent, latent_h, latent_w, x0_rgb);
          step_pm.decoded_rgb = x0_rgb.data();
          step_pm.decoded_w = latent_w;
          step_pm.decoded_h = latent_h;
        }
      }
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, s, steps, arch_.num_layers, arch_.num_layers, final_w, final_h, 1,
                    step_pm);
    }
    res.sample_ms = elapsed_ms(t_sample0);
    sample_arena.release();
    dit_.release_scratch();
    cleanup_dit_scratch.dismiss();

    const int ae_ch = arch_.ae_channels();
    const int dec_lat_h = grid_h * k_patch_size;
    const int dec_lat_w = grid_w * k_patch_size;
    const std::size_t dec_lat_elems = static_cast<std::size_t>(ae_ch) * dec_lat_h * dec_lat_w;
    Arena dec_lat_arena;
    dec_lat_arena.resize(dec_lat_elems * sizeof(float));
    auto* dec_lat_dev = reinterpret_cast<float*>(dec_lat_arena.at(0));
    kernels::denorm_unpatchify_2x2(z_dev, dit_.latent_shift_dev(), dit_.latent_scale_dev(), dec_lat_dev, grid_h, grid_w,
                                   ae_ch, stream);
    gpu::sync_setup(stream);
    z_arena.release();

    pm.dit_ms = res.sample_ms;
    if (!is_decode_) {
      res.latent.resize(dec_lat_elems);
      CUDA_CHECK(cudaMemcpyAsync(res.latent.data(), dec_lat_dev, dec_lat_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                 stream));
      gpu::sync_download(stream);
      res.latent_c = ae_ch;
      res.latent_t = 1;
      res.latent_h = dec_lat_h;
      res.latent_w = dec_lat_w;
      dec_lat_arena.release();
      res.decode_ms = 0.0;
      res.peak_bytes = peak_vram;
    } else {
      const auto t_dec0 = Clock::now();
      pm.stage_ms = 0.0;
      emit_progress(fn, ctx, TELA_STAGE_DECODE_START, steps, steps, 0, arch_.num_layers, final_w, final_h, 1, pm);

      const std::size_t dec_need = flux2_vae::AutoEncoder::decode_working_bytes(gen_h, gen_w);
      prepare_stage_vram(Stage::vae_decode, dec_need, stream);

      std::vector<std::uint8_t> gen_rgb;
      {
        perf::Range nvtx_vae("vae_decode");
        if (!vae_.has_decoder()) {
          const Safetensors vae_st(vae_path_);
          vae_.load_decoder(vae_st, stream);
        }
        const std::size_t dec_cap = remaining_budget_for(Stage::vae_decode);
        gen_rgb = vae_.decode_device(dec_lat_dev, dec_lat_h, dec_lat_w, dec_cap, stream);
        sample_peak();
        dec_lat_arena.release();
        const std::size_t free_after_dec =
            vram::usable_bytes(device_, vram_mapped_bytes(), vram_budget_bytes_, vram_mapped_bytes());
        if (is_oneshot_ || free_after_dec < (std::size_t(1) << 30)) {
          vae_.release_decoder();
        }
      }

      std::vector<std::uint8_t> final_rgb = std::move(gen_rgb);
      if (has_mask) {
        if (canvas.crop_plan.active) {
          final_rgb = engine::inpaint::paste_back_crop(canvas.orig_rgb.data(), final_rgb.data(), canvas.orig_mask, 1,
                                                       canvas.crop_plan, opts_.mask.feather_px);
        } else {
          final_rgb = engine::inpaint::composite_full(canvas.orig_rgb.data(), final_rgb.data(), canvas.orig_mask, 1,
                                                      canvas.height, canvas.width, opts_.mask.feather_px);
        }
      } else if (!canvas.active) {
        if (output_size && (final_w != gen_w || final_h != gen_h)) {
          final_rgb = resize_rgb_bicubic(final_rgb.data(), gen_w, gen_h, final_w, final_h);
        }
        if (opts_.snapback && !refs.empty() && final_w == refs[0].width && final_h == refs[0].height) {
          final_rgb = apply_snapback(final_rgb.data(), refs[0].rgb, final_w, final_h);
        }
      }

      res.decode_ms = elapsed_ms(t_dec0);
      res.frames = std::move(final_rgb);
      res.frame_count = 1;
      res.width = final_w;
      res.height = final_h;
      res.peak_bytes = peak_vram;
    }

    const double total_ms = elapsed_ms(t_total0);
    perf::state().set_field("vram_plan", std::format("resident={}/{}", resident_blocks, arch_.num_layers));
    perf::state().emit({
        .streamed_blocks = arch_.num_layers - resident_blocks,
        .total_blocks = arch_.num_layers,
        .cc = cc_,
        .enc_ms = res.encode_ms,
        .dit_ms = res.sample_ms,
        .vae_ms = res.decode_ms,
        .total_ms = total_ms,
        .load_ms = res.restore_ms,
        .peak_vram_bytes = peak_vram,
    });

    pm.decode_ms = res.decode_ms;
    pm.stage_ms = total_ms;
    if (is_decode_) {
      emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, steps, steps, 0, arch_.num_layers, final_w, final_h, 1, pm);
    }
    emit_progress(fn, ctx, TELA_STAGE_DONE, steps, steps, 0, arch_.num_layers, final_w, final_h, 1, pm);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    if (!configured_) return;
    gpu::DeviceGuard dg(device_);
    dit_.free_vram(stream);
    vae_.release_vram();
    if (text_enc_) {
      text_encoder::release_vram(*text_enc_);
      text_encoder::release_scratch(*text_enc_);
    }
  }

  void release_vram(cudaStream_t stream) noexcept override {
    (void)stream;
    release_vram_impl();
  }

 private:
  enum class Stage : std::uint8_t { text, vae_encode, dit, vae_decode };

  std::size_t stage_owned_bytes(Stage stage) const noexcept {
    switch (stage) {
      case Stage::text: return text_enc_ ? text_encoder::vram_bytes(*text_enc_) : 0;
      case Stage::vae_encode:
      case Stage::vae_decode: return vae_.vram_bytes();
      case Stage::dit: return dit_.vram_mapped_bytes();
    }
    return 0;
  }

  std::size_t stage_usable_bytes(Stage stage) const {
    const std::size_t total_mapped = vram_mapped_bytes();
    const std::size_t peer_mapped = vram::sat_sub(total_mapped, stage_owned_bytes(stage));
    return vram::usable_bytes(device_, total_mapped, vram_budget_bytes_, peer_mapped);
  }

  std::size_t remaining_budget_for(Stage stage) const noexcept {
    if (vram_budget_bytes_ == 0) return 0;
    const std::size_t peer_mapped = vram::sat_sub(vram_mapped_bytes(), stage_owned_bytes(stage));
    return std::max<std::size_t>(1, vram::sat_sub(vram_budget_bytes_, peer_mapped));
  }

  void evict_text_vram(const char* reason) {
    if (!text_enc_ || text_encoder::vram_bytes(*text_enc_) == 0) return;
    text_encoder::release_scratch(*text_enc_);
    text_encoder::release_vram(*text_enc_);
    perf::state().note("text_vram_evict", reason);
  }

  void evict_dit(cudaStream_t stream, const char* reason) {
    if (!dit_.is_loaded()) return;
    if (is_oneshot_) {
      dit_.release_vram();
    } else if (dit_.free_vram(stream)) {
      ++heap_parks_;
      perf::state().record_heap_park(reason);
    }
  }

  void prepare_stage_vram(Stage stage, std::size_t need_bytes, cudaStream_t stream) {
    auto fits = [&] { return stage_usable_bytes(stage) >= need_bytes; };
    auto reclaim_dit = [&](const char* reason) {
      if (dit_.scratch_bytes() > 0) {
        dit_.release_scratch();
        if (fits()) return;
      }
      evict_dit(stream, reason);
    };
    if (fits()) return;
    switch (stage) {
      case Stage::dit:
        evict_text_vram("dit_vram");
        if (!fits()) vae_.release_vram();
        return;
      case Stage::text:
        vae_.release_vram();
        if (!fits()) reclaim_dit("text_vram");
        return;
      case Stage::vae_encode:
        evict_text_vram("vae_vram");
        if (fits()) return;
        vae_.release_decoder();
        if (!fits()) reclaim_dit("vae_vram");
        return;
      case Stage::vae_decode:
        vae_.release_encoder();
        if (fits()) return;
        evict_text_vram("vae_vram");
        if (!fits()) reclaim_dit("vae_vram");
        return;
    }
  }

  void release_vram_impl() noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    dit_.release_vram();
    vae_.release_vram();
    text_enc_.reset();
  }

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  bool configured_ = false;
  fs::path ckpt_path_;
  fs::path vae_path_;
  fs::path te_path_;
  fs::path tok_path_;
  fs::path spill_dir_;
  std::string gpu_name_;
  int cc_ = 0;
  ArchConfig arch_{};
  linear::Format target_format_ = linear::Format::bf16;
  text_encoder::WeightPrecision te_precision_ = text_encoder::WeightPrecision::int8;
  std::vector<lora::File> loras_;
  Options opts_{};
  std::size_t vram_budget_bytes_ = 0;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool is_oneshot_ = false;
  bool is_decode_ = true;
  bool preload_aux_ = false;
  std::uint64_t aux_evictions_ = 0;
  std::uint64_t heap_parks_ = 0;
  const char* degraded_reason_ = "";

  Ideogram4Dit dit_;
  flux2_vae::AutoEncoder vae_;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text_enc_;
};

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<Ideogram4Pipeline>(); }

}

engine::Family family() {
  engine::Family f{};
  f.name = "ideogram4";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = &create_pipeline;
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}
