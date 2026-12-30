#include "models/qwen3vl/qwen3vl.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/norm/norm.h"
#include "models/common/plato_key.h"
#include "text/tokenizer.h"
#include "gpu/memory_plan.h"
#include "models/qwen3vl/kernels/ops.h"
#include "models/qwen3vl/tokens.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <library_types.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::text_encoder {

enum class Nvfp4Mode : std::uint8_t { native, bf16_dequant, emulate };

struct Encoder {
  std::optional<Safetensors> file;
  std::filesystem::path checkpoint_path;
  Config cfg;
  detail::EmbedMeta embed;
  seppia::text::Tokenizer tokenizer;
  Host host;
  linear::Path nvfp4_proj_path = linear::Path::base;
  linear::Path nvfp4_down_path = linear::Path::w4a8;
  Nvfp4Mode nvfp4_mode = Nvfp4Mode::native;
  std::size_t vram_budget = 0;
  std::size_t peer_host_need_bytes = 0;
  bool allow_vram_cache = false;
  std::array<int, 2> saliency_layers = {24, 40};
  std::optional<PlatoKey> plato_key;
  Arena arena;
  Arena lm_vram;
  std::vector<std::size_t> lm_vram_offsets;
  int lm_vram_layers = 0;
  detail::ActObserver act_observer{};
  mutable std::unique_ptr<Pinned> d2h_stage;
  mutable std::unique_ptr<PinnedUploader> uploader;

  Encoder(const std::filesystem::path& checkpoint, const std::filesystem::path& dir, const OpenOptions& opts,
          bool emulate = false, linear::Path proj_path = linear::Path::base,
          linear::Path down_path = linear::Path::w4a8)
      : checkpoint_path(checkpoint),
        tokenizer(load_tokenizer_dir(dir, opts.added_tokens)),
        nvfp4_proj_path(opts.precision == WeightPrecision::nvfp4a8 ? linear::Path::w4a8 : proj_path),
        nvfp4_down_path(opts.precision == WeightPrecision::nvfp4a8 ? linear::Path::w4a8 : down_path),
        nvfp4_mode(emulate ? Nvfp4Mode::emulate : Nvfp4Mode::native),
        vram_budget(opts.vram_budget_bytes),
        peer_host_need_bytes(opts.peer_host_need_bytes),
        allow_vram_cache(opts.allow_vram_cache),
        saliency_layers(opts.saliency_layers) {
    if (opts.precision == WeightPrecision::w4a8) {
      std::error_code ec;
      if (!std::filesystem::exists(checkpoint, ec) || ec) {
        throw std::runtime_error(
            checkpoint.string() +
            ": prebuilt W4A8 INT4 text encoder checkpoint not found (--quant text=int4/w4a8); install the prebuilt "
            "INT4 text encoder, omit --quant text=... to auto-detect, or pass --quant text=w4a16 for on-the-fly CPU "
            "W4A16 repacking");
      }
    }
    file.emplace(checkpoint);
    embed = detail::read_embed_meta(*file);
    cfg = Config::load(*file);
    saliency_layers = resolve_saliency_layers(cfg.layers, opts.saliency_layers);
    if (!opts.plato_key.empty()) {
      plato_key = PlatoKey::load(opts.plato_key, cfg.hidden, opts.target_hidden);
      log("plato_key", "loaded " + opts.plato_key.filename().string() + " (" +
                           std::to_string(plato_key->source_hidden()) + "->" +
                           std::to_string(plato_key->target_hidden()) +
                           (plato_key->has_vision() ? " +vision" : "") +
                           (plato_key->has_token0_sink() ? " +sink" : "") + ")");
    } else if (opts.target_hidden > 0 && cfg.hidden != opts.target_hidden) {
      throw std::runtime_error(checkpoint.string() + ": text encoder hidden dim " + std::to_string(cfg.hidden) +
                               " != target hidden dim " + std::to_string(opts.target_hidden) +
                               " (pass --plato-key <path> to project into target space)");
    }
    const bool load_vis = opts.load_vision && cfg.has_vision();
    const bool ckpt_is_w4a8 = is_w4a8_checkpoint(*file);
    const bool ckpt_is_nvfp4 = is_nvfp4_checkpoint(*file);
    const bool ckpt_is_bf16 = is_bf16_checkpoint(*file);
    if (is_nvfp4_precision(opts.precision)) {
      if (!emulate) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        const gpu::Facts facts = gpu::read(dev);
        if (!facts.has_fp4) {
          nvfp4_mode = Nvfp4Mode::bf16_dequant;
          log("[tela:perf]", "event=text_nvfp4_bf16_fallback reason=non_blackwell_sm_" +
                                 std::to_string(facts.cc) + " impact=dequant_nvfp4_to_bf16");
        }
      }
      host = load_nvfp4(*file, cfg, opts.precision, load_vis, opts.allow_pin, opts.spill_dir, opts.peer_host_need_bytes);
    } else if (ckpt_is_nvfp4) {
      throw std::runtime_error(checkpoint.string() +
                               ": checkpoint is NVFP4; pass --quant text=nvfp4 or --quant text=nvfp4a8");
    } else if (ckpt_is_w4a8) {
      host = load_w4a8(*file, cfg, load_vis, opts.allow_pin, opts.peer_host_need_bytes);
    } else if (opts.precision == WeightPrecision::w4a8) {
      throw std::runtime_error(checkpoint.string() +
                               ": --quant text=int4/w4a8 requires a prebuilt W4A8 INT4 text encoder checkpoint; export "
                               "one via `tela quantize --format int4 --in <int8_ckpt> -o <out.safetensors>` or pass "
                               "`--quant text=w4a16` for on-the-fly CPU W4A16 repacking");
    } else if (opts.precision == WeightPrecision::bf16 ||
               (ckpt_is_bf16 && opts.precision == WeightPrecision::int8)) {
      host = load_bf16(*file, cfg, load_vis, opts.allow_pin, opts.peer_host_need_bytes);
    } else if (opts.precision == WeightPrecision::int4) {
      host = load_w4(*file, cfg, checkpoint, load_vis, opts.spill_dir, opts.peer_host_need_bytes);
    } else {
      host = load(*file, cfg, load_vis, opts.allow_pin, opts.peer_host_need_bytes);
    }
    if (host.region || host.store || !host.mapped_files.empty()) file.reset();
  }
};

namespace {

Nvfp4Mode detect_nvfp4_mode() noexcept {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); dev = 0; }
  return gpu::has_fp4_device(dev) ? Nvfp4Mode::native : Nvfp4Mode::bf16_dequant;
}

constexpr std::size_t k_align = 256;
constexpr std::size_t k_cublas_workspace = std::size_t(4) << 20;
constexpr std::size_t k_tight_vram_bytes = std::size_t(12) << 30;

std::size_t row_bytes_of(const Config& cfg) noexcept { return std::size_t(cfg.hidden) * sizeof(__nv_bfloat16); }

std::size_t rgb_bytes(const Picture& p) { return std::size_t(p.h) * p.w * 3; }

bool same_picture(const Picture& a, const Picture& b) { return a.rgb == b.rgb && a.h == b.h && a.w == b.w; }

std::size_t max_rgb_stage(std::span<const Span> spans) {
  std::size_t peak = 0;
  for (const Span& s : spans) {
    const std::size_t bytes =
        round_up(rgb_bytes(s.first), k_align) +
        (same_picture(s.first, s.second) ? 0 : round_up(rgb_bytes(s.second), k_align));
    peak = std::max(peak, bytes);
  }
  return peak;
}

struct SpanChunk {
  std::size_t span_begin = 0, span_count = 0;
  int patch_begin = 0, patches = 0;
  int merged_begin = 0;
  std::size_t seg_offset = 0;
};

std::vector<SpanChunk> partition_spans(std::span<const Span> spans, int max_chunk_patches, int spatial_merge) {
  std::vector<SpanChunk> chunks;
  std::size_t seg_off = 0;
  int patch_off = 0;
  std::size_t i = 0;
  const int m2 = spatial_merge * spatial_merge;
  while (i < spans.size()) {
    SpanChunk c;
    c.span_begin = i;
    c.patch_begin = patch_off;
    c.merged_begin = patch_off / m2;
    c.seg_offset = seg_off;
    while (i < spans.size()) {
      const int p = spans[i].grid.h * spans[i].grid.w;
      if (c.span_count > 0 && max_chunk_patches > 0 && c.patches + p > max_chunk_patches) break;
      c.patches += p;
      ++c.span_count;
      ++i;
    }
    patch_off += c.patches;
    seg_off += c.span_count + 1;
    chunks.push_back(c);
  }
  return chunks;
}

struct VisionScratch {
  nn::Tensor<float> x{};
  nn::Tensor<float> w_fp32{};
  nn::Tensor<float> b_fp32{};
  nn::Workspace ws{};
  nn::Tensor<float2> rope{};
  nn::Tensor<std::int32_t> segs{};
  nn::Tensor<int2> grids{};
  nn::Workspace rgb{};
  int work_patches = 0;
};

VisionScratch alloc_vision_scratch(nn::Ctx& c, const Config& cfg, std::span<const Span> spans,
                                   std::span<const SpanChunk> chunks) {
  VisionScratch vs;
  int total_patches = 0;
  for (const SpanChunk& ch : chunks) {
    total_patches += ch.patches;
    vs.work_patches = std::max(vs.work_patches, ch.patches);
  }
  const int max_w_rows = std::max({cfg.hidden, cfg.merged_cols(), cfg.vision_ffn, 3 * cfg.vision_hidden});
  const int max_w_cols = std::max({cfg.merged_cols(), cfg.vision_ffn, cfg.vision_hidden, cfg.patch_cols()});
  vs.x = c.alloc<float>(total_patches, cfg.vision_hidden);
  vs.w_fp32 = c.alloc<float>(max_w_rows, max_w_cols);
  vs.b_fp32 = c.alloc<float>(1, max_w_rows);
  vs.ws = c.alloc_ws(k_cublas_workspace);
  vs.rope = c.alloc<float2>(vs.work_patches, cfg.vision_head_dim / 2);
  vs.segs = c.alloc<std::int32_t>(1, int(spans.size() + chunks.size()));
  vs.grids = c.alloc<int2>(1, int(spans.size()));
  vs.rgb = c.alloc_ws(max_rgb_stage(spans));
  return vs;
}

void tf32_linear_into(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, nn::Tensor<float> y,
                      const VisionScratch& vs) {
  if (x.empty() || c.is_measuring()) return;
  const int n = w.rows, k = w.cols;
  vision_ops::widen_bf16(static_cast<const __nv_bfloat16*>(w.codes), vs.w_fp32.data, std::size_t(n) * k, c.stream);
  if (w.bias) vision_ops::widen_bf16(w.bias, vs.b_fp32.data, std::size_t(n), c.stream);
  nn::dense_gemm(c, {.w = vs.w_fp32.data,
                     .x = x.data,
                     .y = y.data,
                     .bias = w.bias ? vs.b_fp32.data : nullptr,
                     .m = x.rows,
                     .n = n,
                     .k = k,
                     .ab_type = CUDA_R_32F,
                     .cd_type = CUDA_R_32F,
                     .compute = CUBLAS_COMPUTE_32F_FAST_TF32,
                     .workspace = vs.ws.data,
                     .workspace_bytes = vs.ws.bytes});
}

nn::Tensor<float> tf32_linear(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, const VisionScratch& vs) {
  auto y = c.alloc<float>(x.rows, w.rows);
  tf32_linear_into(c, x, w, y, vs);
  return y;
}

void run_vision_block(nn::Ctx& c, const Config& cfg, const VisionBlock& blk, nn::Tensor<float> x, const float2* rope,
                      const std::int32_t* segs, int span_count, const VisionScratch& vs) {
  const int vh = cfg.vision_hidden;
  {
    auto sc = c.scope();
    auto qkv_bf16 = c.alloc<__nv_bfloat16>(x.rows, 3 * vh);
    auto attn_bf16 = c.alloc<__nv_bfloat16>(x.rows, vh);
    {
      auto qkv_sc = c.scope();
      auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm1_w, blk.norm1_b, k_vision_eps}(c, x);
      auto qkv_f32 = tf32_linear(c, normed, blk.qkv, vs);
      if (!c.is_measuring()) to_bf16(qkv_f32.data, qkv_bf16.data, qkv_f32.numel(), c.stream);
    }
    nn::attend(c, nn::packed_qkv(qkv_bf16, attn_bf16, cfg.vision_heads, cfg.vision_heads, cfg.vision_head_dim, rope,
                                 cfg.vision_head_dim / 2)
                      .full()
                      .with_segments(segs, span_count));
    {
      auto proj_sc = c.scope();
      auto attn_f32 = c.alloc<float>(x.rows, vh);
      if (!c.is_measuring()) vision_ops::widen_bf16(attn_bf16.data, attn_f32.data, attn_bf16.numel(), c.stream);
      auto proj = tf32_linear(c, attn_f32, blk.proj, vs);
      if (!c.is_measuring()) vision_ops::add_residual(x.data, proj.data, x.numel(), c.stream);
    }
  }
  {
    auto sc = c.scope();
    auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm2_w, blk.norm2_b, k_vision_eps}(c, x);
    auto h = tf32_linear(c, normed, blk.fc1, vs);
    if (!c.is_measuring()) norm::gelu_tanh(h.data, h.numel(), c.stream);
    tf32_linear_into(c, h, blk.fc2, normed, vs);
    if (!c.is_measuring()) vision_ops::add_residual(x.data, normed.data, x.numel(), c.stream);
  }
}

void run_merger(nn::Ctx& c, const Config& cfg, const Merger& m, nn::Tensor<const float> x, int norm_width,
                __nv_bfloat16* out, const VisionScratch& vs) {
  auto sc = c.scope();
  const int m2 = cfg.spatial_merge * cfg.spatial_merge;
  const int mcols = cfg.merged_cols();
  const int merged_rows = x.rows / m2;
  const int norm_rows = (norm_width == mcols) ? merged_rows : x.rows;
  auto normed = nn::LayerNorm<float, __nv_bfloat16>{m.norm_w, m.norm_b, k_vision_eps}(
      c, x.view_as<const float>(norm_rows, norm_width));
  auto h = tf32_linear(c, nn::Tensor<const float>(normed).view_as<const float>(merged_rows, mcols), m.fc1, vs);
  if (!c.is_measuring()) norm::gelu_exact(h.data, h.numel(), c.stream);
  auto y = tf32_linear(c, h, m.fc2, vs);
  if (!c.is_measuring()) to_bf16(y.data, out, y.numel(), c.stream);
}

void embed_vision_patches(nn::Ctx& c, const Config& cfg, const Vision& v, nn::Tensor<const float> patches,
                          nn::Tensor<float> x, const std::int32_t* segs, const int2* grids, int span_count,
                          const VisionScratch& vs) {
  auto sc = c.scope();
  auto patch_out = tf32_linear(c, patches, v.patch, vs);
  if (!c.is_measuring()) {
    vision_ops::add_pos_embed(patch_out.data, v.pos, segs, grids, span_count, x.rows, cfg.vision_hidden, cfg.pos_grid,
                              cfg.spatial_merge, x.data, c.stream);
  }
}

void attend_lm(nn::Ctx& c, int kv_slot_index, int real_index, const Config& cfg, const __nv_bfloat16* q_norm,
               const __nv_bfloat16* k_norm, const Rows& r, nn::Tensor<__nv_bfloat16> qkv,
               nn::Tensor<__nv_bfloat16> attn, __nv_bfloat16* prefix_kv, const AttnCapture* capture) {
  const std::size_t kv_layer = std::size_t(2) * cfg.kv_heads * r.cached_rows * cfg.head_dim;
  __nv_bfloat16* cache = prefix_kv ? (prefix_kv + std::size_t(kv_slot_index) * kv_layer) : nullptr;
  if (r.prefix_rows > 0) {
    auto args = nn::packed_qkv(qkv.slice(0, r.prefix_rows), attn.slice(0, r.prefix_rows), cfg.q_heads, cfg.kv_heads,
                               cfg.head_dim, r.rope, cfg.head_dim / 2)
                    .causal()
                    .write_kv(cache);
    if (cfg.has_qk_norm) args.qk_norm(q_norm, k_norm, cfg.rms_eps);
    nn::attend(c, args);
  }
  const int clip_rows = r.rows - r.prefix_rows;
  const float2* clip_rope = r.rope ? (r.rope + std::size_t(r.prefix_rows) * (cfg.head_dim / 2)) : nullptr;
  {
    auto args = nn::packed_qkv(qkv.slice(r.prefix_rows, clip_rows), attn.slice(r.prefix_rows, clip_rows), cfg.q_heads,
                               cfg.kv_heads, cfg.head_dim, clip_rope, cfg.head_dim / 2)
                    .causal()
                    .with_segments(r.segments, r.clips)
                    .prefix_kv(cache, r.cached_rows);
    if (cfg.has_qk_norm) args.qk_norm(q_norm, k_norm, cfg.rms_eps);
    nn::attend(c, args);
  }

  if (!c.is_measuring() && capture && (real_index == capture->layers[0] || real_index == capture->layers[1])) {
    if (float* dst = (real_index == capture->layers[0]) ? capture->l24 : capture->l40) {
      reduce_prompt_attn(qkv.row(r.prefix_rows), cache, r.cached_rows, capture->clip_rows, capture->prompt_begin,
                         cfg.q_heads, cfg.kv_heads, dst, c.stream);
    }
  }
}

linear::Weight materialize_weight(nn::Ctx&, const linear::Weight& w) { return w; }

linear::Weight materialize_weight(nn::Ctx& c, const W4Linear& w) {
  auto unpacked = c.alloc<std::int8_t>(w.rows, w.cols);
  if (!c.is_measuring()) unpack_w4_to_i8(w.codes, w.params, w.rows, w.cols, unpacked.data, c.stream);
  return {.codes = unpacked.data, .scale = w.scale, .rows = w.rows, .cols = w.cols};
}

linear::Weight prepare_w4a8_weight(nn::Ctx& c, const linear::Weight& w, bool prepared) {
  if (prepared) return w;
  linear::Weight out = w;
  const int groups = w.cols / w.group_size;
  auto ws_t = c.alloc<__half>(groups, w.rows);
  out.w_scale = ws_t.data;
  __nv_bfloat16* ld_eff = nullptr;
  if (w.rank > 0 && w.smooth_scale != nullptr && w.lora_down != nullptr) {
    auto ld_t = c.alloc<__nv_bfloat16>(w.rank, w.cols);
    ld_eff = ld_t.data;
    out.lora_down = ld_eff;
  }
  if (!c.is_measuring()) linear::int4::prepare_weight(w.w_scale, w.lora_down, w.smooth_scale, out, c.stream);
  return out;
}

template <class LayerT, class PrepFn, class NormProjFn, class ProjAddFn>
void run_lm_layer(nn::Ctx& c, int index, const Config& cfg, const LayerT& w, const Rows& r,
                  __nv_bfloat16* prefix_kv, const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows,
                  bool is_single_kv_slot, PrepFn&& prep, NormProjFn&& norm_proj, ProjAddFn&& proj_add,
                  const detail::ActObserver* obs = nullptr) {
  if (r.rows <= 0) return;
  const int a_step = std::max(attn_chunk, 1), m_step = std::max(mlp_chunk_rows, 1);
  const bool observe = (obs != nullptr && obs->observe != nullptr);
  {
    auto attn_scope = c.scope();
    auto qkv = c.alloc<__nv_bfloat16>(r.rows, cfg.qkv_rows());
    auto attn = c.alloc<__nv_bfloat16>(r.rows, cfg.q_dim());
    {
      auto sc = c.scope();
      const linear::Weight qkv_w = prep(w.qkv);
      for (int begin = 0; begin < r.rows; begin += a_step) {
        auto step = c.scope();
        const int n = std::min(a_step, r.rows - begin);
        norm_proj(qkv_w, w.ln1, begin, n, 0, c.is_measuring() ? nullptr : qkv.slice(begin, n).data, false);
      }
    }
    attend_lm(c, is_single_kv_slot ? 0 : index, index, cfg, w.q_norm, w.k_norm, r, qkv, attn, prefix_kv, capture);
    if (observe && !c.is_measuring()) obs->observe(obs->ctx, index, 1, attn.data, r.rows, cfg.q_dim(), c.stream);
    {
      auto sc = c.scope();
      const linear::Weight o_w = prep(w.o);
      for (int begin = 0; begin < r.rows; begin += a_step) {
        auto step = c.scope();
        const int n = std::min(a_step, r.rows - begin);
        proj_add(o_w, c.is_measuring() ? nullptr : attn.slice(begin, n).data, begin, n, cfg.q_dim(), false);
      }
    }
  }
  auto run_mlp_chunk = [&](auto&& get_gate_up, auto&& get_down, int begin, int n) {
    auto step = c.scope();
    auto act = c.alloc<__nv_bfloat16>(n, cfg.ffn);
    {
      auto gate_sc = c.scope();
      norm_proj(get_gate_up(), w.ln2, begin, n, 2, act.data, true);
    }
    if (observe && !c.is_measuring()) obs->observe(obs->ctx, index, 3, act.data, n, cfg.ffn, c.stream);
    {
      auto down_sc = c.scope();
      proj_add(get_down(), act.data, begin, n, cfg.ffn, true);
    }
  };
  if (r.rows <= m_step) {
    run_mlp_chunk([&] { return prep(w.gate_up); }, [&] { return prep(w.down); }, 0, r.rows);
  } else {
    auto mlp_sc = c.scope();
    const linear::Weight gate_up_w = prep(w.gate_up);
    const linear::Weight down_w = prep(w.down);
    for (int begin = 0; begin < r.rows; begin += m_step)
      run_mlp_chunk([&] { return gate_up_w; }, [&] { return down_w; }, begin, std::min(m_step, r.rows - begin));
  }
}

template <class LayerT>
void forward_lm_layer_int8(nn::Ctx& c, int index, const Config& cfg, const LayerT& w, const Rows& r, float* h,
                           __nv_bfloat16* prefix_kv, const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows,
                           bool is_single_kv_slot, const detail::ActObserver* obs = nullptr) {
  const bool observe = (obs != nullptr && obs->observe != nullptr);
  run_lm_layer(
      c, index, cfg, w, r, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot,
      [&](const auto& lw) { return materialize_weight(c, lw); },
      [&](const linear::Weight& iw, const __nv_bfloat16* ln, int begin, int n, int obs_id, __nv_bfloat16* dst,
          bool swiglu) {
        if (observe) {
          auto obs_sc = c.scope();
          auto normed = c.alloc<__nv_bfloat16>(n, cfg.hidden);
          if (!c.is_measuring()) {
            rms_norm_f32_to_bf16(h + std::size_t(begin) * cfg.hidden, ln, n, cfg.hidden, cfg.rms_eps, normed.data, c.stream);
            obs->observe(obs->ctx, index, obs_id, normed.data, n, cfg.hidden, c.stream);
          }
        }
        auto coded_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, n, cfg.hidden));
        if (!c.is_measuring()) {
          const linear::Coded xq = rms_norm_quantize_int8(h + std::size_t(begin) * cfg.hidden, ln, n, cfg.hidden,
                                                          cfg.rms_eps, coded_ws.data, c.stream);
          if (swiglu) linear::int8::multiply_swiglu(xq, iw, dst, c.stream);
          else linear::int8::multiply(xq, iw, dst, c.stream);
        }
      },
      [&](const linear::Weight& iw, const __nv_bfloat16* x, int begin, int n, int cols, bool) {
        nn::Linear proj{.w = iw, .format = linear::Format::int8, .chunk_rows = 0};
        auto delta = proj(c, nn::Tensor<const __nv_bfloat16>{x, n, cols});
        if (!c.is_measuring())
          add_residual(h + std::size_t(begin) * cfg.hidden, delta.data, std::size_t(n) * cfg.hidden, c.stream);
      },
      obs);
}

template <class LayerT, class PrepFn>
void run_lm_layer_bf16(nn::Ctx& c, int index, const Config& cfg, const LayerT& w, const Rows& rows, float* h,
                       __nv_bfloat16* prefix_kv, const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows,
                       bool is_single_kv_slot, PrepFn&& prep) {
  run_lm_layer(
      c, index, cfg, w, rows, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot,
      std::forward<PrepFn>(prep),
      [&](const linear::Weight& lw, const __nv_bfloat16* ln, int begin, int n, int, __nv_bfloat16* dst, bool swiglu) {
        auto normed = c.alloc<__nv_bfloat16>(n, cfg.hidden);
        auto gate_up = swiglu ? c.alloc<__nv_bfloat16>(n, 2 * cfg.ffn) : nn::Tensor<__nv_bfloat16>{};
        if (!c.is_measuring()) {
          rms_norm_f32_to_bf16(h + std::size_t(begin) * cfg.hidden, ln, n, cfg.hidden, cfg.rms_eps, normed.data, c.stream);
          linear::bf16::multiply({normed.data, nullptr, n, cfg.hidden}, lw, swiglu ? gate_up.data : dst, c.stream);
          if (swiglu) linear::bf16::quantize(linear::Input::swiglu, gate_up.data, n, cfg.ffn, dst, c.stream);
        }
      },
      [&](const linear::Weight& lw, const __nv_bfloat16* x, int begin, int n, int cols, bool) {
        auto delta = c.alloc<__nv_bfloat16>(n, cfg.hidden);
        if (!c.is_measuring()) {
          linear::bf16::multiply({x, nullptr, n, cols}, lw, delta.data, c.stream);
          add_residual(h + std::size_t(begin) * cfg.hidden, delta.data, std::size_t(n) * cfg.hidden, c.stream);
        }
      });
}

linear::Weight ensure_nvfp4_scales(nn::Ctx& c, const linear::Weight& src, bool scales_packed) {
  if (scales_packed) return src;
  linear::Weight out = src;
  auto packed = c.alloc_ws(std::size_t(src.rows) * (src.cols / linear::nvfp4::k_block_elems));
  if (!c.is_measuring()) {
    linear::nvfp4::pack_weight_scales(src.block_scale, static_cast<std::uint8_t*>(packed.data), src.rows, src.cols,
                                      c.stream);
  }
  out.block_scale = static_cast<const std::uint8_t*>(packed.data);
  return out;
}

linear::Weight dequant_bf16(nn::Ctx& c, const linear::Weight& src, bool scales_packed) {
  auto dst = c.alloc<__nv_bfloat16>(src.rows, src.cols);
  {
    auto sc = c.scope();
    const linear::Weight packed = ensure_nvfp4_scales(c, src, scales_packed);
    if (!c.is_measuring()) linear::nvfp4::dequantize_weight(packed, dst.data, c.stream);
  }
  return {.codes = dst.data, .rows = src.rows, .cols = src.cols};
}

void run_nvfp4_gemm(nn::Ctx& c, const linear::Coded& xq, const linear::Weight& w, __nv_bfloat16* y, linear::Path path,
                    bool is_swiglu, bool emulate) {
  if (!emulate) {
    if (c.is_measuring()) return;
    if (is_swiglu) linear::nvfp4::multiply_swiglu(xq, w, y, c.stream, path);
    else linear::nvfp4::multiply(xq, w, y, c.stream, path);
    return;
  }
  auto sc = c.scope();
  auto x_f32 = c.alloc<float>(xq.rows, xq.cols);
  auto w_f32 = c.alloc<float>(w.rows, w.cols);
  auto y_f32 = c.alloc<float>(xq.rows, w.rows);
  auto ws = c.alloc_ws(k_cublas_workspace);
  if (c.is_measuring()) return;
  detail::dequantize_nvfp4_coded_f32(xq, path, x_f32.data, c.stream);
  linear::nvfp4::dequantize_weight(w, w_f32.data, c.stream);
  nn::dense_gemm(c, {.w = w_f32.data, .x = x_f32.data, .y = y_f32.data, .bias = nullptr, .m = xq.rows, .n = w.rows,
                     .k = w.cols, .ab_type = CUDA_R_32F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
                     .workspace = ws.data, .workspace_bytes = ws.bytes});
  if (is_swiglu) detail::dual_swiglu_f32_to_bf16(y_f32.data, y, xq.rows, w.rows / 2, c.stream);
  else to_bf16(y_f32.data, y, std::size_t(xq.rows) * w.rows, c.stream);
}

void forward_lm_layer_nvfp4(nn::Ctx& c, int index, const Config& cfg, const LayerNvfp4& w, const Rows& r, float* h,
                            __nv_bfloat16* prefix_kv, linear::Path proj_path, linear::Path down_path,
                            const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                            Nvfp4Mode mode = Nvfp4Mode::native) {
  if (mode == Nvfp4Mode::bf16_dequant) {
    run_lm_layer_bf16(c, index, cfg, w, r, h, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot,
                      [&](const linear::Weight& lw) { return dequant_bf16(c, lw, w.scales_packed); });
    return;
  }
  const bool emulate = (mode == Nvfp4Mode::emulate);
  run_lm_layer(
      c, index, cfg, w, r, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot,
      [&](const linear::Weight& lw) { return ensure_nvfp4_scales(c, lw, w.scales_packed); },
      [&](const linear::Weight& lw, const __nv_bfloat16* ln, int begin, int n, int, __nv_bfloat16* dst, bool swiglu) {
        auto normed = c.alloc<__nv_bfloat16>(n, cfg.hidden);
        auto coded_ws = c.alloc_ws(linear::nvfp4::coded_bytes(linear::Input::plain, n, cfg.hidden, proj_path));
        linear::Coded xq{.rows = n, .cols = cfg.hidden};
        if (!c.is_measuring()) {
          rms_norm_f32_to_bf16(h + std::size_t(begin) * cfg.hidden, ln, n, cfg.hidden, cfg.rms_eps, normed.data, c.stream);
          xq = linear::nvfp4::quantize(linear::Input::plain, normed.data, n, cfg.hidden, coded_ws.data, c.stream,
                                       lw.hadamard, lw.smooth_scale, proj_path);
        }
        run_nvfp4_gemm(c, xq, lw, dst, proj_path, swiglu, emulate);
      },
      [&](const linear::Weight& lw, const __nv_bfloat16* x, int begin, int n, int, bool is_down) {
        const linear::Path path = is_down ? down_path : proj_path;
        auto coded_ws = c.alloc_ws(linear::nvfp4::coded_bytes(linear::Input::plain, n, lw.cols, path));
        auto delta = c.alloc<__nv_bfloat16>(n, cfg.hidden);
        linear::Coded xq{.rows = n, .cols = lw.cols};
        if (!c.is_measuring())
          xq = linear::nvfp4::quantize(linear::Input::plain, x, n, lw.cols, coded_ws.data, c.stream, lw.hadamard,
                                       lw.smooth_scale, path);
        run_nvfp4_gemm(c, xq, lw, delta.data, path, false, emulate);
        if (!c.is_measuring())
          add_residual(h + std::size_t(begin) * cfg.hidden, delta.data, std::size_t(n) * cfg.hidden, c.stream);
      });
}

std::size_t resolve_vram_budget(std::size_t explicit_budget_bytes) {
  return explicit_budget_bytes > 0 ? explicit_budget_bytes : parse::default_vram_budget_bytes();
}

struct PassPlan {
  int ring_slots = slots;
  int attn_chunk = k_mlp_chunk;
  int mlp_chunk_rows = k_mlp_chunk;
  int max_vision_patches = 0;
  bool is_single_kv_slot = false;
  bool offload_ds12 = false;
};

constexpr std::size_t k_sub3gb_budget_bytes = std::size_t(3) << 30;

std::size_t query_text_usable_bytes(std::size_t owned_bytes, std::size_t cap_bytes) {
  const std::size_t usable = vram::usable_bytes(-1, owned_bytes, cap_bytes);
  return (cap_bytes > 0 && cap_bytes <= k_sub3gb_budget_bytes) ? usable / 2 : usable;
}

std::size_t measure_pass_workspace(const Config& cfg, int rows, int vision_rows,
                                   int total_patches, int cached_rows, const PassPlan& p,
                                   std::size_t lm_work_bytes) {
  const std::size_t kv_bytes =
      std::size_t(p.is_single_kv_slot ? 1 : cfg.layers) * 2 * cfg.kv_heads * cached_rows * cfg.head_dim * 2;
  const std::size_t ds_one = std::size_t(std::max(vision_rows, 0)) * row_bytes_of(cfg);
  const int work_patches = (p.max_vision_patches > 0) ? std::min(total_patches, p.max_vision_patches) : total_patches;
  const std::size_t vision_scratch =
      (total_patches > 0 && cfg.has_vision())
          ? (std::size_t(total_patches) * cfg.vision_hidden * sizeof(float) +
             std::size_t(work_patches) *
                 (std::size_t(cfg.vision_ffn + 1280) * 4 + std::size_t(4 * cfg.vision_hidden) * 2 + 288) +
             (std::size_t(100) << 20))
          : 0;
  const std::size_t phase0 = kv_bytes + (cfg.deepstack_count + 1) * ds_one + vision_scratch;
  const std::size_t lm_ds = p.offload_ds12 ? ds_one : std::size_t(cfg.deepstack_count) * ds_one;
  const std::size_t h_bytes = std::size_t(std::max(rows, 1)) * cfg.hidden * sizeof(float);
  const std::size_t phase2 = kv_bytes + lm_ds + h_bytes + lm_work_bytes + std::size_t(rows) * 512;
  return std::max(phase0, phase2);
}

struct Stack {
  int prefix_rows = 0, rows = 0;
  std::vector<Span> spans;
  std::vector<std::int32_t> segments;
  std::vector<std::int32_t> text, vision;
  std::vector<__nv_bfloat16> embeds;
  std::vector<float2> rope;
  bool capture_saliency = false;
  int capture_prompt_begin = 0, capture_clip_rows = 0;
};

template <class OnVision, class OnText>
void walk_tokens(const Tokens& t, std::span<const std::uint8_t> vision_keep, OnVision&& on_vision, OnText&& on_text) {
  if (!vision_keep.empty() && vision_keep.size() != t.vision.size())
    throw std::runtime_error("text encoder: vision_keep size " + std::to_string(vision_keep.size()) +
                             " != vision tokens " + std::to_string(t.vision.size()));
  for (std::size_t r = 0, v = 0; r < t.ids.size(); ++r) {
    if (v < t.vision.size() && t.vision[v] == int(r)) {
      on_vision(r, vision_keep.empty() || vision_keep[v] != 0);
      ++v;
    } else {
      on_text(r);
    }
  }
}

class EmbedReader {
 public:
  explicit EmbedReader(const Encoder& e) : meta_(e.embed), hidden_(e.cfg.hidden) {
    if (e.file) {
      mapped_ = e.file->at(std::string(e.cfg.lm_root()) + "embed_tokens.weight").data;
    } else {
      stream_.open(meta_.shard_path, std::ios::binary);
      if (!stream_) throw std::runtime_error("text encoder: cannot open " + meta_.shard_path.string());
      if (meta_.dtype == Dtype::i8) i8_buf_.resize(std::size_t(hidden_));
    }
  }

  void append_row(std::int32_t token_id, std::vector<__nv_bfloat16>& dst) {
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= meta_.vocab_rows)
      throw std::out_of_range("text encoder: token id out of embed_tokens range");
    const std::size_t row = static_cast<std::size_t>(token_id);
    const std::size_t at = dst.size();
    dst.resize(at + std::size_t(hidden_));
    auto read_bytes = [&](void* out, std::size_t row_bytes) {
      const std::uint64_t pos =
          static_cast<std::uint64_t>(meta_.offset_bytes) + static_cast<std::uint64_t>(row) * row_bytes;
      stream_.seekg(static_cast<std::streamoff>(pos));
      stream_.read(static_cast<char*>(out), static_cast<std::streamsize>(row_bytes));
      if (!stream_) throw std::runtime_error("text encoder: failed reading embed_tokens row");
    };
    if (meta_.dtype == Dtype::bf16) {
      const std::size_t row_bytes = std::size_t(hidden_) * sizeof(__nv_bfloat16);
      if (mapped_) std::memcpy(dst.data() + at, mapped_ + row * row_bytes, row_bytes);
      else read_bytes(dst.data() + at, row_bytes);
      return;
    }
    const std::int8_t* codes = mapped_ ? (reinterpret_cast<const std::int8_t*>(mapped_) + row * std::size_t(hidden_))
                                       : (read_bytes(i8_buf_.data(), std::size_t(hidden_)), i8_buf_.data());
    detail::dequant_embed_int8(codes, meta_.scales[row], dst.data() + at, hidden_, meta_.convrot_256);
  }

 private:
  const detail::EmbedMeta& meta_;
  int hidden_ = 0;
  const std::byte* mapped_ = nullptr;
  std::ifstream stream_;
  std::vector<std::int8_t> i8_buf_;
};

void append_token_rows(Stack& s, const Tokens& t, const Config& cfg, EmbedReader& embeds,
                       std::span<const std::uint8_t> vision_keep) {
  const int base = s.rows;
  const auto table = rope(t, cfg);
  const std::size_t pairs = std::size_t(cfg.head_dim / 2);
  int kept = 0;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) {
        if (!keep) {
          s.vision.push_back(-1);
          return;
        }
        s.vision.push_back(base + kept++);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      },
      [&](std::size_t r) {
        s.text.push_back(base + kept++);
        embeds.append_row(t.ids[r], s.embeds);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      });
  s.rows += kept;
}

void append_sheet_rows(Stack& s, const Tokens& t, const Config& cfg, std::span<const Picture> sheets,
                       EmbedReader& embeds, std::span<const std::uint8_t> vision_keep) {
  append_token_rows(s, t, cfg, embeds, vision_keep);
  for (std::size_t g = 0; g < t.grids.size(); ++g) s.spans.push_back({sheets[g], sheets[g], t.grids[g]});
}

void append_clip_rows(Stack& s, const Tokens& t, const Config& cfg, const Clip& clip, EmbedReader& embeds,
                      std::span<const std::uint8_t> vision_keep) {
  append_token_rows(s, t, cfg, embeds, vision_keep);
  std::size_t g = 0;
  for (const Video& video : clip.videos) {
    const std::size_t n = video.frames.size();
    for (std::size_t i = 0; i < n; i += 2, ++g)
      s.spans.push_back({video.frames[i], video.frames[std::min(i + 1, n - 1)], t.grids[g]});
  }
}

void append_vkeep_slice(std::vector<std::uint8_t>& out, std::span<const std::uint8_t> keep, std::size_t expected,
                        const char* kind) {
  if (keep.empty()) {
    out.insert(out.end(), expected, 1);
  } else {
    if (keep.size() != expected)
      throw std::runtime_error(std::string("text encoder: ") + kind + " vision_keep size mismatch");
    out.insert(out.end(), keep.begin(), keep.end());
  }
}

std::vector<std::uint8_t> build_clip_vkeep(const Clip& clip, const Tokens& t, int spatial_merge) {
  if (std::none_of(clip.videos.begin(), clip.videos.end(), [](const Video& v) { return !v.vision_keep.empty(); }))
    return {};
  std::vector<std::uint8_t> out;
  out.reserve(t.vision.size());
  std::size_t g = 0;
  for (const Video& video : clip.videos) {
    const std::size_t blocks = (video.frames.size() + 1) / 2;
    std::size_t count = 0;
    for (std::size_t b = 0; b < blocks; ++b, ++g)
      count += std::size_t(t.grids[g].h / spatial_merge) * (t.grids[g].w / spatial_merge);
    append_vkeep_slice(out, video.vision_keep, count, "video");
  }
  return out;
}

struct KeptRows {
  std::vector<std::uint8_t> tags;
  std::vector<std::uint8_t> keep;
};

KeptRows filter_rows(const Tokens& t, std::span<const std::uint8_t> vision_keep) {
  if (vision_keep.empty()) return {t.tags, {}};
  KeptRows out;
  out.tags.reserve(t.tags.size());
  out.keep.reserve(t.tags.size());
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) {
        out.keep.push_back(keep ? 1 : 0);
        if (keep) out.tags.push_back(t.tags[r]);
      },
      [&](std::size_t r) {
        out.keep.push_back(1);
        out.tags.push_back(t.tags[r]);
      });
  return out;
}

std::vector<std::uint8_t> join_keep(const KeptRows& prefix, const KeptRows& clip) {
  if (prefix.keep.empty() && clip.keep.empty()) return {};
  std::vector<std::uint8_t> out = prefix.keep.empty() ? std::vector<std::uint8_t>(prefix.tags.size(), 1) : prefix.keep;
  if (clip.keep.empty()) out.insert(out.end(), clip.tags.size(), 1);
  else out.insert(out.end(), clip.keep.begin(), clip.keep.end());
  return out;
}

void kept_vision_meta(const Tokens& t, std::span<const std::uint8_t> vision_keep, std::int32_t vision_end_id,
                      int offset, std::vector<std::int32_t>& vision_rows_out, int* after_last_vision_end = nullptr) {
  int kept = 0, last_ve = -1;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t, bool keep) {
        if (keep) vision_rows_out.push_back(offset + kept++);
      },
      [&](std::size_t r) {
        if (t.ids[r] == vision_end_id) last_ve = kept;
        ++kept;
      });
  if (after_last_vision_end) *after_last_vision_end = last_ve + 1;
}

std::vector<std::uint8_t> build_prefix_vkeep(std::span<const Picture> sheets, const Tokens& head, int spatial_merge) {
  if (std::none_of(sheets.begin(), sheets.end(), [](const Picture& p) { return !p.vision_keep.empty(); })) return {};
  std::vector<std::uint8_t> out;
  out.reserve(head.vision.size());
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::size_t count = std::size_t(head.grids[i].h / spatial_merge) * (head.grids[i].w / spatial_merge);
    append_vkeep_slice(out, sheets[i].vision_keep, count, "sheet");
  }
  return out;
}

template <class T>
T* upload(const std::vector<T>& v, void* at, cudaStream_t stream) {
  if (!v.empty()) CUDA_CHECK(cudaMemcpyAsync(at, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return static_cast<T*>(at);
}

std::size_t index_bytes(const Stack& s) {
  Bump b = Bump::measure();
  b.alloc<std::int32_t>(s.segments.size());
  b.alloc<std::int32_t>(s.text.size());
  b.alloc<std::int32_t>(s.vision.size());
  return b.bytes();
}

template <class LayerT>
LayerT dummy_lm_layer(const Config& cfg) {
  LayerT w{};
  w.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  w.o = {.rows = cfg.hidden, .cols = cfg.q_dim()};
  w.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  w.down = {.rows = cfg.hidden, .cols = cfg.ffn};
  return w;
}

std::size_t measure_lm_work(const Config& cfg, WeightPrecision precision, int rows, int attn_chunk, int mlp_chunk_rows,
                            Nvfp4Mode nvfp4_mode = Nvfp4Mode::native,
                            int w4a8_group_size = linear::int4::default_group_size,
                            int w4a8_rank = linear::int4::default_rank, bool w4a8_has_smooth = true,
                            bool w4a8_prepared = true, linear::Path nvfp4_proj_path = linear::Path::base,
                            linear::Path nvfp4_down_path = linear::Path::w4a8, bool nvfp4_scales_packed = true,
                            const detail::ActObserver* obs = nullptr) {
  nn::Ctx c = nn::Ctx::measure();
  const Rows r{.rows = rows};
  if (precision == WeightPrecision::bf16) {
    forward_lm_layer_bf16(c, 0, cfg, dummy_lm_layer<Layer>(cfg), r, nullptr, nullptr, nullptr, attn_chunk,
                          mlp_chunk_rows, false);
  } else if (is_nvfp4_precision(precision)) {
    LayerNvfp4 w = dummy_lm_layer<LayerNvfp4>(cfg);
    w.scales_packed = nvfp4_scales_packed;
    const linear::Path ep = (precision == WeightPrecision::nvfp4a8) ? linear::Path::w4a8 : nvfp4_proj_path;
    const linear::Path ed = (precision == WeightPrecision::nvfp4a8) ? linear::Path::w4a8 : nvfp4_down_path;
    forward_lm_layer_nvfp4(c, 0, cfg, w, r, nullptr, nullptr, ep, ed, nullptr, attn_chunk, mlp_chunk_rows, false,
                           nvfp4_mode);
  } else if (precision == WeightPrecision::w4a8) {
    LayerW4A8 w = dummy_lm_layer<LayerW4A8>(cfg);
    const auto* dummy_ptr = reinterpret_cast<const __nv_bfloat16*>(std::uintptr_t(256));
    for (linear::Weight* lw : {&w.qkv, &w.o, &w.gate_up, &w.down}) {
      lw->rank = w4a8_rank;
      lw->group_size = w4a8_group_size;
      if (w4a8_rank > 0) lw->lora_down = dummy_ptr;
      if (w4a8_has_smooth) lw->smooth_scale = dummy_ptr;
    }
    forward_lm_layer(c, 0, cfg, w, r, nullptr, nullptr, w4a8_prepared, nullptr, attn_chunk, mlp_chunk_rows, false);
  } else if (precision == WeightPrecision::int4) {
    forward_lm_layer_int8(c, 0, cfg, dummy_lm_layer<LayerW4>(cfg), r, nullptr, nullptr, nullptr, attn_chunk,
                          mlp_chunk_rows, false, obs);
  } else {
    forward_lm_layer_int8(c, 0, cfg, dummy_lm_layer<Layer>(cfg), r, nullptr, nullptr, nullptr, attn_chunk,
                          mlp_chunk_rows, false, obs);
  }
  return std::max(c.total_bytes(), std::size_t(rows) * row_bytes_of(cfg));
}

PassPlan make_pass_plan(const Config& cfg, WeightPrecision precision, std::size_t slot_bytes, int rows,
                        int vision_rows, int total_patches, int prefix_rows, std::size_t clips_count,
                        bool save_prefix, std::size_t usable_bytes, Nvfp4Mode nvfp4_mode = Nvfp4Mode::native,
                        bool require_full_kv = false) {
  PassPlan base;
  const bool is_tight = usable_bytes <= k_tight_vram_bytes;
  const int base_slots = (precision == WeightPrecision::int8 && !is_tight) ? slots : 2;
  const int clamped_rows = std::max(rows, 1);
  base.attn_chunk = base.mlp_chunk_rows = (is_tight && clamped_rows > 2500) ? 1024
                                          : (clamped_rows > k_mlp_chunk ? 2048 : std::min(clamped_rows, k_mlp_chunk));
  if (total_patches > 8192) base.max_vision_patches = is_tight ? 4096 : (total_patches > 16384 ? 8192 : 0);
  const std::size_t ds_one = std::size_t(std::max(vision_rows, 0)) * row_bytes_of(cfg);
  base.offload_ds12 = (cfg.deepstack_count >= 3) && (ds_one > (std::size_t(64) << 20)) &&
                      (is_tight || ds_one > (std::size_t(100) << 20));
  const std::size_t lm_work = measure_lm_work(cfg, precision, clamped_rows, base.attn_chunk, base.mlp_chunk_rows, nvfp4_mode);

  std::vector<PassPlan> cands;
  std::vector<vram::Option> opts;
  auto push = [&](bool single_kv, int ring_n, double extra_ms) {
    PassPlan p = base;
    p.is_single_kv_slot = single_kv;
    p.ring_slots = ring_n;
    cands.push_back(p);
    opts.push_back({.workspace_bytes = measure_pass_workspace(cfg, clamped_rows, vision_rows, total_patches, prefix_rows, p, lm_work),
                    .ring_bytes = std::size_t(ring_n) * slot_bytes, .extra_ms = extra_ms});
  };
  if (prefix_rows > 0 && require_full_kv) {
    push(false, base_slots, 0.0);
    push(false, 1, 50.0);
  } else if (prefix_rows > 0 && save_prefix) {
    push(false, base_slots, 0.0);
    if (clips_count > 1) { push(false, 1, 50.0); push(true, 2, 1e6); push(true, 1, 2e6); }
    else { push(true, 2, 1.0); push(true, 1, 50.0); }
  } else {
    push(prefix_rows > 0, base_slots, 0.0);
    push(prefix_rows > 0, 1, 50.0);
  }
  const vram::Pick chosen = vram::pick(usable_bytes, {}, opts, 22.0, 1.0);
  return cands[chosen.index >= 0 ? std::size_t(chosen.index) : (cands.size() - 1)];
}

struct Layout {
  enum Id {
    ring,
    prefix_kv,
    vision_scratch,
    merged,
    ds0,
    ds1,
    ds2,
    embeds,
    h,
    lm_work,
    final_norm,
    attn_l24,
    attn_l40,
    rope,
    indices,
    count
  };
  std::vector<Slot> slots = std::vector<Slot>(count);
  Placement placed;
};

Layout lay_out(const Encoder& e, const Stack& s, int cached_rows, const PassPlan& plan, bool apply_final_norm) {
  const Config& cfg = e.cfg;
  const Host& host = e.host;
  Layout l;
  const int vrows = int(s.vision.size());
  const std::size_t rbytes = row_bytes_of(cfg);
  const auto all = [](std::size_t b) { return Slot{b, 0, 2}; };
  const auto lm = [](std::size_t b) { return Slot{b, 2, 2}; };
  const int kv_layers = plan.is_single_kv_slot ? 1 : cfg.layers;

  l.slots[Layout::ring] = all(std::size_t(plan.ring_slots) * host.pieces.slot_bytes);
  l.slots[Layout::prefix_kv] = all(std::size_t(kv_layers) * 2 * cfg.kv_heads * cached_rows * cfg.head_dim * 2);
  l.slots[Layout::vision_scratch] = Slot{vision_bytes_budgeted(s.spans, plan.max_vision_patches, cfg), 0, 0};
  l.slots[Layout::merged] = Slot{std::size_t(vrows) * rbytes, 0, 1};
  l.slots[Layout::ds0] = all(cfg.deepstack_count > 0 ? std::size_t(vrows) * rbytes : 0);
  l.slots[Layout::ds1] = Slot{cfg.deepstack_count > 1 ? std::size_t(vrows) * rbytes : 0, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::ds2] = Slot{cfg.deepstack_count > 2 ? std::size_t(vrows) * rbytes : 0, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::embeds] = Slot{s.embeds.size() * sizeof(__nv_bfloat16), 1, 1};
  l.slots[Layout::h] = Slot{std::size_t(s.rows) * cfg.hidden * sizeof(float), 1, 2};
  l.slots[Layout::lm_work] = lm(measure_lm_work(
      cfg, host.precision, s.rows, plan.attn_chunk, plan.mlp_chunk_rows, e.nvfp4_mode, host.w4a8_group_size,
      host.w4a8_rank, host.w4a8_has_smooth, host.w4a8_weights_prepared, e.nvfp4_proj_path, e.nvfp4_down_path,
      host.nvfp4_scales_packed, e.act_observer.observe ? &e.act_observer : nullptr));
  l.slots[Layout::final_norm] =
      lm((apply_final_norm && cfg.has_final_norm && !host.final_norm.empty()) ? rbytes : 0);
  const std::size_t attn_bytes = s.capture_saliency ? std::size_t(cached_rows + s.capture_clip_rows) * sizeof(float) : 0;
  l.slots[Layout::attn_l24] = lm(attn_bytes);
  l.slots[Layout::attn_l40] = lm(attn_bytes);
  l.slots[Layout::rope] = lm(s.rope.size() * sizeof(float2));
  l.slots[Layout::indices] = all(index_bytes(s));
  l.placed = arena::pack_slots(l.slots);
  return l;
}

struct PassOut {
  std::vector<__nv_bfloat16> states;
  std::vector<float> attn_l24, attn_l40;
};

template <class RunLayerFn>
void stream_layers_pageable(const Encoder& e, std::byte* ring_device, int ring_slots, int layer_limit,
                            cudaStream_t compute, RunLayerFn&& run_layer_fn) {
  if (ring_slots < 1 || ring_slots > 2)
    throw std::invalid_argument("stream_layers_pageable: ring_slots must be 1 or 2");
  const int num_layers = (layer_limit > 0 && layer_limit < e.cfg.layers) ? layer_limit : e.cfg.layers;
  const std::size_t slot_bytes = e.host.pieces.slot_bytes;
  if (!e.uploader) e.uploader = std::make_unique<PinnedUploader>("text_layer_unpinned");
  std::byte* dev[2] = {ring_device, ring_slots > 1 ? ring_device + slot_bytes : nullptr};

  int cuda_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cuda_dev));
  gpu::Event start = gpu::Event::create();
  gpu::Event copied[2] = {gpu::Event::create(), gpu::Event::create()};
  gpu::Event freed[2] = {gpu::Event::create(), gpu::Event::create()};
  gpu::Stream copy = gpu::Stream::create(true, true);
  start.record(compute);
  start.wait_on(copy);

  std::mutex mu;
  std::condition_variable cv;
  int enqueued = 0, released = 0;
  bool stop = false;
  std::exception_ptr err;

  struct DrainGuard {
    PinnedUploader* up;
    ~DrainGuard() noexcept {
      if (up) up->drain();
    }
  } drain_guard{e.uploader.get()};

  std::jthread uploader([&] {
    try {
      CUDA_CHECK(cudaSetDevice(cuda_dev));
      const bool from_mmap = e.file.has_value();
      bool used_mmap = false;
      std::vector<DevCopy> batch;
      for (int layer = 0; layer < num_layers; ++layer) {
        const int s = layer % ring_slots;
        if (layer >= ring_slots) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return released > layer - ring_slots || stop; });
          if (stop) return;
          lk.unlock();
          freed[s].wait_on(copy);
        }
        const auto& layer_copies = e.host.pieces.copies[static_cast<std::size_t>(e.host.vision_piece_count + layer)];
        batch.clear();
        batch.reserve(layer_copies.size());
        for (const Copy& c : layer_copies) {
          if (c.file) {
            const auto off = c.file->offset_of(c.host, c.bytes);
            if (!off) throw std::invalid_argument("qwen3vl: copy outside mapped file");
            const ByteSource src{c.host, c.bytes, c.file, *off};
            if (!used_mmap && detail::source_uses_mmap(src)) used_mmap = true;
            batch.push_back({dev[s] + c.offset, src});
          } else if (from_mmap) {
            const ByteSource src = e.file->slice(c.host, c.bytes);
            if (!used_mmap && detail::source_uses_mmap(src)) used_mmap = true;
            batch.push_back({dev[s] + c.offset, src});
          } else {
            batch.push_back({dev[s] + c.offset, {c.host, c.bytes, nullptr, 0}});
          }
        }
        e.uploader->upload_batch(batch, copy);
        copied[s].record(copy);
        {
          std::lock_guard<std::mutex> lk(mu);
          enqueued = layer + 1;
        }
        cv.notify_all();
      }
      if (used_mmap && e.file &&
          os::plan_host_tier(vram::sat_add(e.file->total_bytes(), e.peer_host_need_bytes), 0,
                             cuda::probe_host_budget()) == os::HostTier::disk) {
        detail::release_checkpoint_pages(*e.file);
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(mu);
        err = std::current_exception();
        stop = true;
      }
      cv.notify_all();
    }
  });

  struct StopGuard {
    std::mutex& mu;
    std::condition_variable& cv;
    bool& stop;
    ~StopGuard() {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv.notify_all();
    }
  } stop_guard{mu, cv, stop};

  {
    gpu::PaceWindow pace_window;
    for (int layer = 0; layer < num_layers; ++layer) {
      const int s = layer % ring_slots;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return enqueued > layer || err != nullptr; });
        if (err) std::rethrow_exception(err);
      }
      copied[s].wait_on(compute);
      run_layer_fn(layer, dev[s]);
      freed[s].record(compute);
      {
        std::lock_guard<std::mutex> lk(mu);
        released = layer + 1;
      }
      cv.notify_all();
      gpu::pace(compute);
    }
  }
  uploader.join();
  if (err) std::rethrow_exception(err);
}

std::uint64_t sheet_pixel_digest(std::span<const Picture> sheets) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix_bytes = [&](const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  };
  const std::size_t count = sheets.size();
  mix_bytes(&count, sizeof(count));
  for (const Picture& pic : sheets) {
    const int dims[2] = {pic.h, pic.w};
    mix_bytes(dims, sizeof(dims));
    if (pic.rgb && pic.h > 0 && pic.w > 0) mix_bytes(pic.rgb, std::size_t(pic.h) * pic.w * 3);
  }
  return h;
}

std::vector<std::pair<int, int>> extract_grids(const Tokens& t) {
  std::vector<std::pair<int, int>> out;
  out.reserve(t.grids.size());
  for (const Grid& g : t.grids) out.emplace_back(g.h, g.w);
  return out;
}

template <class OnLayerDone>
void run_lm_layers(const Encoder& e, Arena& arena, const Layout& l, const Stack& s, int cached_rows,
                   const PassPlan& plan, const VisionOut& vout, const std::int32_t* segments,
                   const std::int32_t* vision, const AttnCapture* cap, const std::vector<__nv_bfloat16>& ds1_host,
                   const std::vector<__nv_bfloat16>& ds2_host, std::unique_ptr<Ring>& pinned_ring, int lm_piece_offset,
                   int layer_limit, cudaStream_t stream, OnLayerDone&& on_layer_done) {
  const Config& cfg = e.cfg;
  const int num_layers = (layer_limit > 0 && layer_limit < cfg.layers) ? layer_limit : cfg.layers;
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };
  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = bf(Layout::prefix_kv);
  const detail::ActObserver* obs = e.act_observer.observe ? &e.act_observer : nullptr;
  const std::size_t lm_bytes = l.slots[Layout::lm_work].bytes;
  std::byte* const lm_base = at(Layout::lm_work);

  const Rows rows{.rows = s.rows,
                  .prefix_rows = s.prefix_rows,
                  .cached_rows = cached_rows,
                  .segments = segments,
                  .clips = int(s.segments.size()) - 1,
                  .rope = upload(s.rope, at(Layout::rope), stream)};

  const auto exec_layer = [&](int layer, const std::byte* slot) {
    nn::Ctx ctx = nn::Ctx::over(lm_base, lm_bytes, stream);
    const WeightPrecision prec = e.host.precision;
    if (prec == WeightPrecision::bf16) {
      forward_lm_layer_bf16(ctx, layer, cfg, layer_bf16_at(slot, cfg), rows, h_ptr, kv_ptr, cap, plan.attn_chunk,
                            plan.mlp_chunk_rows, plan.is_single_kv_slot);
    } else if (is_nvfp4_precision(prec)) {
      forward_lm_layer_nvfp4(
          ctx, layer, cfg,
          layer_nvfp4_at(slot, e.host.nvfp4_hadamard, e.host.nvfp4_scales_packed, e.host.nvfp4_has_pre_scale, cfg),
          rows, h_ptr, kv_ptr, e.nvfp4_proj_path, e.nvfp4_down_path, cap, plan.attn_chunk, plan.mlp_chunk_rows,
          plan.is_single_kv_slot, e.nvfp4_mode);
    } else if (prec == WeightPrecision::w4a8) {
      forward_lm_layer(ctx, layer, cfg,
                       layer_w4a8_at(slot, e.host.w4a8_group_size, e.host.w4a8_rank, e.host.w4a8_has_smooth,
                                     e.host.w4a8_weights_prepared, cfg),
                       rows, h_ptr, kv_ptr, e.host.w4a8_weights_prepared, cap, plan.attn_chunk,
                       plan.mlp_chunk_rows, plan.is_single_kv_slot);
    } else if (prec == WeightPrecision::int4) {
      forward_lm_layer_int8(ctx, layer, cfg, layer_w4_at(slot, cfg), rows, h_ptr, kv_ptr, cap, plan.attn_chunk,
                            plan.mlp_chunk_rows, plan.is_single_kv_slot, obs);
    } else {
      forward_lm_layer_int8(ctx, layer, cfg, layer_at(slot, cfg), rows, h_ptr, kv_ptr, cap, plan.attn_chunk,
                            plan.mlp_chunk_rows, plan.is_single_kv_slot, obs);
    }
    if (layer < cfg.deepstack_count && !s.vision.empty()) {
      __nv_bfloat16* ds_ptr = vout.deepstack[std::size_t(layer)];
      if (plan.offload_ds12 && layer > 0) {
        const auto& src = (layer == 1) ? ds1_host : ds2_host;
        CUDA_CHECK(cudaMemcpyAsync(vout.deepstack[0], src.data(), src.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream));
        ds_ptr = vout.deepstack[0];
      }
      scatter(Scatter::add, h_ptr, ds_ptr, vision, int(s.vision.size()), cfg.hidden, stream);
    }
    on_layer_done(layer);
  };

  if (e.lm_vram_layers >= num_layers && e.lm_vram.capacity() > 0) {
    gpu::PaceWindow pace_window;
    for (int layer = 0; layer < num_layers; ++layer) {
      exec_layer(layer, e.lm_vram.at(e.lm_vram_offsets[static_cast<std::size_t>(layer)]));
      gpu::pace(stream);
    }
  } else if (pinned_ring) {
    gpu::PaceWindow pace_window;
    for (int layer = 0; layer < num_layers; ++layer) {
      auto slot = pinned_ring->lease(lm_piece_offset + layer);
      exec_layer(layer, slot.ptr);
      slot.release();
      gpu::pace(stream);
    }
    pinned_ring.reset();
  } else {
    stream_layers_pageable(e, at(Layout::ring), std::clamp(plan.ring_slots, 1, 2), num_layers, stream, exec_layer);
  }
}

PassOut readback_pass_outputs(const Encoder& e, Arena& arena, const Layout& l, const Stack& s, int cached_rows,
                              const AttnCapture& cap, std::vector<__nv_bfloat16>& prefix_kv, bool need_kv,
                              bool apply_final_norm, cudaStream_t stream) {
  const Config& cfg = e.cfg;
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = reinterpret_cast<__nv_bfloat16*>(at(Layout::prefix_kv));
  auto* const final_out = reinterpret_cast<__nv_bfloat16*>(at(Layout::lm_work));
  if (apply_final_norm && cfg.has_final_norm && !e.host.final_norm.empty()) {
    auto* d_norm = reinterpret_cast<__nv_bfloat16*>(at(Layout::final_norm));
    CUDA_CHECK(cudaMemcpyAsync(d_norm, e.host.final_norm.data(), row_bytes_of(cfg), cudaMemcpyHostToDevice, stream));
    rms_norm_f32_to_bf16(h_ptr, d_norm, s.rows, cfg.hidden, cfg.rms_eps, final_out, stream);
  } else {
    to_bf16(h_ptr, final_out, std::size_t(s.rows) * cfg.hidden, stream);
  }

  const std::size_t states_bytes = std::size_t(s.rows) * row_bytes_of(cfg);
  const std::size_t kv_bytes = (s.prefix_rows > 0 && need_kv) ? l.slots[Layout::prefix_kv].bytes : 0;
  const std::size_t need_d2h = states_bytes + kv_bytes;
  if (need_d2h > 0 && (!e.d2h_stage || e.d2h_stage->size() < need_d2h)) {
    e.d2h_stage.reset();
    try {
      e.d2h_stage = try_pin(need_d2h, os::host_pin_headroom_bytes());
      if (e.d2h_stage && !e.d2h_stage->is_pinned()) e.d2h_stage.reset();
    } catch (const std::exception&) {
      e.d2h_stage.reset();
    }
    if (!e.d2h_stage) {
      perf::state().note("text_d2h_pageable", "pinned_alloc_failed");
    }
  }

  PassOut out;
  out.states.resize(std::size_t(s.rows) * cfg.hidden);
  if (kv_bytes > 0) prefix_kv.resize(kv_bytes / sizeof(__nv_bfloat16));
  if (s.capture_saliency) {
    const std::size_t n = std::size_t(cached_rows) + s.capture_clip_rows;
    out.attn_l24.resize(n);
    out.attn_l40.resize(n);
  }
  {
    gpu::StreamSyncGuard d2h_guard{stream};
    if (s.capture_saliency) {
      const std::size_t n = out.attn_l24.size();
      CUDA_CHECK(cudaMemcpyAsync(out.attn_l24.data(), cap.l24, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(out.attn_l40.data(), cap.l40, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (e.d2h_stage && e.d2h_stage->size() >= need_d2h) {
      std::byte *d2h_states = e.d2h_stage->data(), *d2h_kv = d2h_states + states_bytes;
      CUDA_CHECK(cudaMemcpyAsync(d2h_states, final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
      if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(d2h_kv, kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      d2h_guard.dismiss();
      std::memcpy(out.states.data(), d2h_states, states_bytes);
      if (kv_bytes > 0) std::memcpy(prefix_kv.data(), d2h_kv, kv_bytes);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(out.states.data(), final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
      if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(prefix_kv.data(), kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      d2h_guard.dismiss();
    }
  }
  return out;
}

PassOut run_pass(const Encoder& e, Arena& arena, const Stack& s, int cached_rows,
                 std::vector<__nv_bfloat16>& prefix_kv, bool need_kv, bool apply_final_norm, cudaStream_t stream) {
  const Config& cfg = e.cfg;
  if (!s.spans.empty() && e.host.vision_piece_count == 0)
    throw std::runtime_error("text encoder: vision inputs provided but vision tower is not loaded");

  int total_patches = 0;
  for (const Span& sp : s.spans) total_patches += sp.grid.h * sp.grid.w;
  const std::size_t cap_bytes = resolve_vram_budget(e.vram_budget);
  const std::size_t usable = query_text_usable_bytes(arena.capacity(), cap_bytes);
  const bool use_cached_kv = (s.prefix_rows == 0 && cached_rows > 0);
  const bool require_full_kv = use_cached_kv || (s.prefix_rows > 0 && need_kv);
  const PassPlan plan = make_pass_plan(cfg, e.host.precision, e.host.pieces.slot_bytes, s.rows, int(s.vision.size()),
                                       total_patches, cached_rows, 1, require_full_kv, usable, e.nvfp4_mode,
                                       require_full_kv);

  const Layout l = lay_out(e, s, cached_rows, plan, apply_final_norm);
  if (arena.capacity() < l.placed.peak || (cap_bytes > 0 && arena.capacity() > l.placed.peak))
    arena.resize(l.placed.peak);
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };

  Bump idx = Bump::over(at(Layout::indices), l.slots[Layout::indices].bytes);
  const auto* segments = upload(s.segments, idx.alloc<std::int32_t>(s.segments.size()), stream);
  const auto* text = upload(s.text, idx.alloc<std::int32_t>(s.text.size()), stream);
  const auto* vision = upload(s.vision, idx.alloc<std::int32_t>(s.vision.size()), stream);
  if (use_cached_kv) {
    const std::size_t actual_bytes = prefix_kv.size() * sizeof(__nv_bfloat16);
    const std::size_t slot_bytes = l.slots[Layout::prefix_kv].bytes;
    if (actual_bytes != slot_bytes) {
      throw std::runtime_error(
          std::format("text encoder: prefix_kv size mismatch ({} bytes vs {} slot bytes)", actual_bytes, slot_bytes));
    }
    upload(prefix_kv, at(Layout::prefix_kv), stream);
  }

  const VisionOut vout{bf(Layout::merged), {bf(Layout::ds0), bf(Layout::ds1), bf(Layout::ds2), nullptr}};
  std::unique_ptr<Ring> pinned_ring;
  std::unique_ptr<Pieces> lm_only_pieces;
  int lm_piece_offset = e.host.vision_piece_count;
  if (s.spans.empty()) {
    if (e.host.is_pinned()) {
      if (e.host.vision_piece_count > 0) {
        lm_only_pieces = std::make_unique<Pieces>(
            Pieces{{e.host.pieces.copies.begin() + e.host.vision_piece_count, e.host.pieces.copies.end()},
                   e.host.pieces.slot_bytes});
        pinned_ring = std::make_unique<Ring>(*lm_only_pieces, plan.ring_slots, at(Layout::ring), stream);
      } else {
        pinned_ring = std::make_unique<Ring>(e.host.pieces, plan.ring_slots, at(Layout::ring), stream);
      }
      pinned_ring->prefetch();
      lm_piece_offset = 0;
    }
  } else if (e.host.is_pinned()) {
    pinned_ring = std::make_unique<Ring>(e.host.pieces, plan.ring_slots, at(Layout::ring), stream);
    pinned_ring->prefetch();
    run_vision_pieces(*pinned_ring, cfg, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream);
  } else {
    if (!e.uploader) e.uploader = std::make_unique<PinnedUploader>("text_layer_unpinned");
    PinnedUploader::DrainGuard v_drain(*e.uploader);
    Pieces v_only{{e.host.pieces.copies.begin(), e.host.pieces.copies.begin() + e.host.vision_piece_count},
                  e.host.pieces.slot_bytes};
    Ring v_ring(v_only, plan.ring_slots, at(Layout::ring), stream, e.uploader.get());
    v_ring.prefetch();
    run_vision_pieces(v_ring, cfg, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream);
  }

  std::vector<__nv_bfloat16> ds1_host, ds2_host;
  if (plan.offload_ds12 && !s.vision.empty()) {
    const std::size_t elems = std::size_t(s.vision.size()) * cfg.hidden;
    ds1_host.resize(elems);
    ds2_host.resize(elems);
    CUDA_CHECK(cudaMemcpyAsync(ds1_host.data(), vout.deepstack[1], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(ds2_host.data(), vout.deepstack[2], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream));
    gpu::sync_download(stream);
  }

  AttnCapture cap;
  if (s.capture_saliency) {
    const std::size_t attn_bytes = l.slots[Layout::attn_l24].bytes;
    cap = {s.capture_prompt_begin, s.capture_clip_rows, reinterpret_cast<float*>(at(Layout::attn_l24)),
           reinterpret_cast<float*>(at(Layout::attn_l40)), e.saliency_layers};
    CUDA_CHECK(cudaMemsetAsync(cap.l24, 0, attn_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(cap.l40, 0, attn_bytes, stream));
  }

  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  scatter(Scatter::copy, h_ptr, upload(s.embeds, at(Layout::embeds), stream), text, int(s.text.size()), cfg.hidden,
          stream);
  if (!s.vision.empty())
    scatter(Scatter::copy, h_ptr, vout.merged, vision, int(s.vision.size()), cfg.hidden, stream);

  run_lm_layers(e, arena, l, s, cached_rows, plan, vout, segments, vision, s.capture_saliency ? &cap : nullptr,
                ds1_host, ds2_host, pinned_ring, lm_piece_offset, cfg.layers, stream, [](int) {});
  return readback_pass_outputs(e, arena, l, s, cached_rows, cap, prefix_kv, need_kv, apply_final_norm, stream);
}

std::size_t clips_per_pass(const Encoder& e, int prefix_rows, int clip_rows, std::size_t clips, bool save_prefix) {
  const Config& cfg = e.cfg;
  const std::size_t budget = resolve_vram_budget(e.vram_budget);
  const std::size_t avail = query_text_usable_bytes(e.arena.capacity(), budget);
  const PassPlan p =
      make_pass_plan(cfg, e.host.precision, e.host.pieces.slot_bytes, prefix_rows + clip_rows, prefix_rows + clip_rows,
                     0, prefix_rows, clips, save_prefix || clips > 1, avail, e.nvfp4_mode);
  const std::size_t kv_layers = p.is_single_kv_slot ? 1 : cfg.layers;
  const std::size_t unpack_elem =
      e.host.precision == WeightPrecision::int4
          ? 1 : (is_nvfp4_precision(e.host.precision) && e.nvfp4_mode == Nvfp4Mode::bf16_dequant) ? sizeof(__nv_bfloat16) : 0;
  const std::size_t unpack = std::size_t(2) * cfg.ffn * cfg.hidden * unpack_elem;
  const std::size_t fixed = std::size_t(p.ring_slots) * e.host.pieces.slot_bytes +
                            kv_layers * 2 * cfg.kv_heads * prefix_rows * cfg.head_dim * 2 +
                            std::size_t(p.mlp_chunk_rows) * (std::size_t(cfg.ffn) * 2 + std::size_t(cfg.hidden) * 3) +
                            unpack + (std::size_t(256) << 20);
  const std::size_t per_row = std::size_t(cfg.hidden) * sizeof(float) +
                              std::size_t(cfg.qkv_rows() + cfg.q_dim()) * 2 + 3 * row_bytes_of(cfg);
  if (avail <= fixed) return 1;
  return std::clamp<std::size_t>((avail - fixed) / per_row / std::max(clip_rows, 1), 1, clips);
}

}

std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches, const Config& cfg) {
  if (spans.empty() || !cfg.has_vision()) return 0;
  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches, cfg.spatial_merge);
  nn::Ctx c = nn::Ctx::measure();
  const VisionScratch vs = alloc_vision_scratch(c, cfg, spans, chunks);
  const nn::Tensor<float> x_chunk = vs.x.slice(0, vs.work_patches);

  Vision v{};
  v.patch = {.rows = cfg.vision_hidden, .cols = cfg.patch_cols()};
  v.blocks.resize(1);
  v.blocks[0].qkv = {.rows = 3 * cfg.vision_hidden, .cols = cfg.vision_hidden};
  v.blocks[0].proj = {.rows = cfg.vision_hidden, .cols = cfg.vision_hidden};
  v.blocks[0].fc1 = {.rows = cfg.vision_ffn, .cols = cfg.vision_hidden};
  v.blocks[0].fc2 = {.rows = cfg.vision_hidden, .cols = cfg.vision_ffn};
  v.deepstack[0].fc1 = {.rows = cfg.merged_cols(), .cols = cfg.merged_cols()};
  v.deepstack[0].fc2 = {.rows = cfg.hidden, .cols = cfg.merged_cols()};
  v.merger.fc1 = {.rows = cfg.merged_cols(), .cols = cfg.merged_cols()};
  v.merger.fc2 = {.rows = cfg.hidden, .cols = cfg.merged_cols()};

  {
    auto patch_sc = c.scope();
    auto patches_buf = c.alloc<float>(vs.work_patches, cfg.patch_cols());
    embed_vision_patches(c, cfg, v, patches_buf, x_chunk, nullptr, nullptr, 0, vs);
  }
  run_vision_block(c, cfg, v.blocks[0], x_chunk, nullptr, nullptr, 0, vs);
  if (cfg.deepstack_count > 0) run_merger(c, cfg, v.deepstack[0], x_chunk, cfg.merged_cols(), nullptr, vs);
  run_merger(c, cfg, v.merger, x_chunk, cfg.vision_hidden, nullptr, vs);
  return c.total_bytes();
}

std::size_t vision_bytes(std::span<const Span> spans, const Config& cfg) { return vision_bytes_budgeted(spans, 0, cfg); }

void patchify(std::span<const Span> spans, const Config& cfg, void* rgb_scratch, float* out, cudaStream_t stream) {
  auto* stage = static_cast<std::uint8_t*>(rgb_scratch);
  const int pcols = cfg.patch_cols();
  int offset = 0;
  for (const Span& s : spans) {
    const std::size_t bytes0 = rgb_bytes(s.first);
    CUDA_CHECK(cudaMemcpyAsync(stage, s.first.rgb, bytes0, cudaMemcpyHostToDevice, stream));
    const std::uint8_t* rgb1 = stage;
    if (!same_picture(s.first, s.second)) {
      std::uint8_t* stage1 = stage + round_up(bytes0, k_align);
      CUDA_CHECK(cudaMemcpyAsync(stage1, s.second.rgb, rgb_bytes(s.second), cudaMemcpyHostToDevice, stream));
      rgb1 = stage1;
    }
    vision_ops::patchify_span(stage, s.first.h, s.first.w, rgb1, s.second.h, s.second.w, s.grid.h, s.grid.w,
                              cfg.patch_size, cfg.temporal_patch, cfg.spatial_merge,
                              out + std::size_t(offset) * pcols, stream);
    offset += s.grid.h * s.grid.w;
  }
}

void run_vision_pieces(Ring& ring, const Config& cfg, int v_pieces, std::span<const Span> spans, void* scratch,
                       const VisionOut& out, int max_chunk_patches, cudaStream_t stream) {
  const std::vector<VisionStage> schedule = vision_schedule(cfg, v_pieces);
  if (spans.empty()) {
    for (int p = 0; p < v_pieces; ++p) {
      auto guard = ring.lease(p);
      guard.release();
    }
    return;
  }

  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches, cfg.spatial_merge);
  nn::Ctx c = nn::Ctx::over(scratch, vision_bytes_budgeted(spans, max_chunk_patches, cfg), stream);
  const VisionScratch vs = alloc_vision_scratch(c, cfg, spans, chunks);

  std::vector<std::int32_t> all_segs;
  all_segs.reserve(spans.size() + chunks.size());
  std::vector<int2> all_grids(spans.size());
  for (const SpanChunk& ch : chunks) {
    std::int32_t off = 0;
    all_segs.push_back(0);
    for (std::size_t j = 0; j < ch.span_count; ++j) {
      const Span& s = spans[ch.span_begin + j];
      off += s.grid.h * s.grid.w;
      all_segs.push_back(off);
      all_grids[ch.span_begin + j] = make_int2(s.grid.h, s.grid.w);
    }
  }
  {
    gpu::StreamSyncGuard sg(stream);
    upload(all_segs, vs.segs.data, stream);
    upload(all_grids, vs.grids.data, stream);
  }

  const bool single_chunk = chunks.size() == 1;
  auto single_patch_sc = c.scope();
  auto single_patches = single_chunk ? c.alloc<float>(vs.work_patches, cfg.patch_cols()) : nn::Tensor<float>{};
  if (single_chunk) {
    patchify(spans, cfg, vs.rgb.data, single_patches.data, stream);
    vision_ops::build_rope(vs.segs.data, vs.grids.data, int(spans.size()), vs.work_patches, cfg.vision_head_dim,
                           cfg.spatial_merge, vs.rope.data, stream);
  }

  std::vector<const std::byte*> slot_ptrs(static_cast<std::size_t>(v_pieces));
  for (int p = 0; p < v_pieces; ++p) slot_ptrs[std::size_t(p)] = ring.slot(p);
  const Vision v = vision_at(slot_ptrs, cfg);

  for (int piece = 0; piece < int(schedule.size()); ++piece) {
    const VisionStage& st = schedule[std::size_t(piece)];
    auto guard = ring.lease(piece);
    for (const SpanChunk& ch : chunks) {
      const auto x_chunk = vs.x.slice(ch.patch_begin, ch.patches);
      const std::int32_t* segs_c = vs.segs.data + ch.seg_offset;
      const int2* grids_c = vs.grids.data + ch.span_begin;
      if (!single_chunk) {
        vision_ops::build_rope(segs_c, grids_c, int(ch.span_count), ch.patches, cfg.vision_head_dim, cfg.spatial_merge,
                               vs.rope.data, stream);
      }
      if (piece == 0) {
        if (single_chunk) {
          embed_vision_patches(c, cfg, v, single_patches, x_chunk, segs_c, grids_c, int(ch.span_count), vs);
          single_patch_sc.rewind();
        } else {
          auto patch_sc = c.scope();
          auto patches_buf = c.alloc<float>(ch.patches, cfg.patch_cols());
          patchify(spans.subspan(ch.span_begin, ch.span_count), cfg, vs.rgb.data, patches_buf.data, stream);
          embed_vision_patches(c, cfg, v, patches_buf, x_chunk, segs_c, grids_c, int(ch.span_count), vs);
        }
      }
      for (int i = st.pre_begin; i < st.pre_end; ++i)
        run_vision_block(c, cfg, v.blocks[std::size_t(i)], x_chunk, vs.rope.data, segs_c, int(ch.span_count), vs);
      if (st.ds_tap >= 0 && st.ds_tap < cfg.deepstack_count) {
        run_merger(c, cfg, v.deepstack[std::size_t(st.ds_tap)], x_chunk, cfg.merged_cols(),
                   out.deepstack[std::size_t(st.ds_tap)] + std::size_t(ch.merged_begin) * cfg.hidden, vs);
      }
      for (int i = st.post_begin; i < st.post_end; ++i)
        run_vision_block(c, cfg, v.blocks[std::size_t(i)], x_chunk, vs.rope.data, segs_c, int(ch.span_count), vs);
      if (st.emit_final) {
        run_merger(c, cfg, v.merger, x_chunk, cfg.vision_hidden,
                   out.merged + std::size_t(ch.merged_begin) * cfg.hidden, vs);
      }
    }
    guard.release();
  }
}

void run_vision(Ring& ring, const Config& cfg, std::span<const Span> spans, void* scratch, const VisionOut& out,
                cudaStream_t stream) {
  run_vision_pieces(ring, cfg, vision_pieces, spans, scratch, out, 0, stream);
}

void forward_lm_layer(nn::Ctx& c, int index, const Config& cfg, const Layer& w, const Rows& rows, float* h,
                      __nv_bfloat16* prefix_kv, const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows,
                      bool is_single_kv_slot) {
  forward_lm_layer_int8(c, index, cfg, w, rows, h, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot);
}

void forward_lm_layer_bf16(nn::Ctx& c, int index, const Config& cfg, const Layer& w, const Rows& rows, float* h,
                           __nv_bfloat16* prefix_kv, const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows,
                           bool is_single_kv_slot) {
  run_lm_layer_bf16(c, index, cfg, w, rows, h, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot,
                    [](const linear::Weight& lw) { return lw; });
}

void forward_lm_layer(nn::Ctx& c, int index, const Config& cfg, const LayerW4A8& w, const Rows& rows, float* h,
                      __nv_bfloat16* prefix_kv, bool weights_prepared, const AttnCapture* capture, int attn_chunk,
                      int mlp_chunk_rows, bool is_single_kv_slot) {
  run_lm_layer(
      c, index, cfg, w, rows, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot,
      [&](const linear::Weight& lw) { return prepare_w4a8_weight(c, lw, weights_prepared); },
      [&](const linear::Weight& iw, const __nv_bfloat16* ln, int begin, int n, int, __nv_bfloat16* dst, bool swiglu) {
        auto normed = c.alloc<__nv_bfloat16>(n, cfg.hidden);
        auto coded_ws = c.alloc_ws(linear::w4a8::coded_bytes(linear::Input::plain, n, cfg.hidden, iw.rank, iw.group_size));
        if (!c.is_measuring()) {
          rms_norm_f32_to_bf16(h + std::size_t(begin) * cfg.hidden, ln, n, cfg.hidden, cfg.rms_eps, normed.data, c.stream);
          const linear::Coded xq = linear::w4a8::quantize(linear::Input::plain, normed.data, n, cfg.hidden, iw, coded_ws.data, c.stream);
          if (swiglu) linear::w4a8::multiply_swiglu(xq, iw, dst, c.stream);
          else linear::w4a8::multiply(xq, iw, dst, c.stream);
        }
      },
      [&](const linear::Weight& iw, const __nv_bfloat16* x, int begin, int n, int cols, bool) {
        auto coded_ws = c.alloc_ws(linear::w4a8::coded_bytes(linear::Input::plain, n, cols, iw.rank, iw.group_size));
        auto delta = c.alloc<__nv_bfloat16>(n, cfg.hidden);
        if (!c.is_measuring()) {
          const linear::Coded xq = linear::w4a8::quantize(linear::Input::plain, x, n, cols, iw, coded_ws.data, c.stream);
          linear::w4a8::multiply(xq, iw, delta.data, c.stream);
          add_residual(h + std::size_t(begin) * cfg.hidden, delta.data, std::size_t(n) * cfg.hidden, c.stream);
        }
      });
}

void forward_lm_layer(nn::Ctx& c, int index, const Config& cfg, const LayerNvfp4& w, const Rows& rows, float* h,
                      __nv_bfloat16* prefix_kv, linear::Path proj_path, linear::Path down_path,
                      const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot) {
  forward_lm_layer_nvfp4(c, index, cfg, w, rows, h, prefix_kv, proj_path, down_path, capture, attn_chunk,
                         mlp_chunk_rows, is_single_kv_slot, detect_nvfp4_mode());
}

namespace detail {

std::unique_ptr<Encoder, Close> open_nvfp4_emulated(
    const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer, linear::Path proj_path,
    linear::Path down_path, std::span<const std::pair<std::string_view, std::int32_t>> added_tokens) {
  OpenOptions opts{.precision = WeightPrecision::nvfp4, .allow_pin = true, .added_tokens = added_tokens};
  return std::unique_ptr<Encoder, Close>(new Encoder(checkpoint, tokenizer, opts, true, proj_path, down_path));
}

void set_act_observer(Encoder& encoder, ActObserver observer) { encoder.act_observer = observer; }

}

WeightPrecision default_precision() { return WeightPrecision::int8; }

std::size_t checkpoint_store_bytes(const std::filesystem::path& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (path.empty() || !fs::exists(path, ec) || ec) return 0;
  if (fs::is_regular_file(path, ec) && !ec) {
    const auto sz = fs::file_size(path, ec);
    return ec ? 0 : static_cast<std::size_t>(sz);
  }
  if (!fs::is_directory(path, ec) || ec) return 0;
  std::size_t total = 0;
  for (const auto& entry : fs::directory_iterator(path, ec)) {
    std::error_code f_ec;
    if (!fs::is_regular_file(entry.path(), f_ec) || f_ec) continue;
    if (parse::ascii_lower(entry.path().extension().string()) != ".safetensors") continue;
    const auto sz = fs::file_size(entry.path(), f_ec);
    if (!f_ec) total += static_cast<std::size_t>(sz);
  }
  return total;
}

std::size_t estimate_host_bytes(const std::filesystem::path& path, WeightPrecision precision) {
  const std::size_t store = checkpoint_store_bytes(path);
  if (store == 0) {
    const bool is_w4 =
        precision == WeightPrecision::int4 || precision == WeightPrecision::w4a8 || is_nvfp4_precision(precision);
    return is_w4 ? (std::size_t(16) << 30) : (std::size_t(24) << 30);
  }
  if (precision == WeightPrecision::int4) return (store * 5) / 8;
  return store;
}

std::size_t streaming_working_set_bytes(const Config& cfg, WeightPrecision precision) {
  constexpr std::size_t k_base_working_set_bytes = std::size_t(256) << 20;
  if (cfg.hidden <= 0 || cfg.ffn <= 0 || cfg.q_heads <= 0 || cfg.kv_heads <= 0 || cfg.head_dim <= 0)
    return k_base_working_set_bytes;
  std::size_t stage_bytes = 0;
  switch (precision) {
    case WeightPrecision::int8:
    case WeightPrecision::int4:
    case WeightPrecision::w4a8:
    case WeightPrecision::nvfp4:
    case WeightPrecision::nvfp4a8:
    case WeightPrecision::bf16:
      stage_bytes = layer_slot_bytes(precision, cfg);
      break;
  }
  return vram::sat_add(stage_bytes, k_base_working_set_bytes);
}

void Close::operator()(Encoder* encoder) const { delete encoder; }

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     const OpenOptions& opts) {
  return std::unique_ptr<Encoder, Close>(new Encoder(checkpoint, tokenizer, opts));
}

const Config& config(const Encoder& encoder) noexcept { return encoder.cfg; }

const seppia::text::Tokenizer& tokenizer(const Encoder& encoder) noexcept { return encoder.tokenizer; }

void set_vram_budget(Encoder& encoder, std::size_t bytes) {
  encoder.vram_budget = bytes;
  if (encoder.lm_vram.capacity() > 0 && bytes > 0 &&
      bytes < vram::sat_add(encoder.lm_vram.capacity(), std::size_t(3) << 30)) {
    release_vram(encoder);
  }
}

void set_vram_cache(Encoder& encoder, bool enable) {
  encoder.allow_vram_cache = enable;
  if (!enable) release_vram(encoder);
}

void release_vram(Encoder& encoder) noexcept {
  encoder.lm_vram.release();
  encoder.lm_vram_offsets.clear();
  encoder.lm_vram_layers = 0;
}

void release_scratch(Encoder& encoder) {
  encoder.arena.release();
  if (encoder.plato_key) encoder.plato_key->release_gpu();
  if (encoder.uploader) encoder.uploader->release_gpu();
  encoder.d2h_stage.reset();
}

std::size_t vram_bytes(const Encoder& encoder) noexcept {
  return encoder.arena.capacity() + encoder.lm_vram.capacity();
}

std::size_t host_allocated_bytes(const Encoder& encoder) noexcept {
  if (encoder.host.region) return encoder.host.region->size();
  if (encoder.host.store && !encoder.host.store.spilled() && encoder.host.store.ram())
    return encoder.host.store.ram()->size();
  return 0;
}

std::size_t host_spill_bytes(const Encoder& encoder) noexcept {
  if (encoder.host.store && encoder.host.store.spilled()) return encoder.host.store.total_bytes();
  return 0;
}

os::HostTier host_tier(const Encoder& encoder) noexcept {
  if (encoder.host.is_pinned()) return os::HostTier::host_pinned;
  if (encoder.host.region || (encoder.host.store && !encoder.host.store.spilled()))
    return os::HostTier::host_pageable;
  if (encoder.host.store && encoder.host.store.spilled()) return os::HostTier::disk;
  std::size_t file_bytes = encoder.file ? encoder.file->total_bytes() : 0;
  for (const auto& mf : encoder.host.mapped_files)
    if (mf) file_bytes = vram::sat_add(file_bytes, mf->size());
  if (file_bytes == 0) return os::HostTier::disk;
  return os::plan_host_tier(vram::sat_add(file_bytes, encoder.peer_host_need_bytes), 0,
                            cuda::probe_host_budget()) != os::HostTier::disk
             ? os::HostTier::host_pageable
             : os::HostTier::disk;
}

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget, bool save_prefix, const Config& cfg) {
  const std::size_t slot_bytes = layer_slot_bytes(precision, cfg);
  const int m2 = cfg.spatial_merge * cfg.spatial_merge;
  const int patches = std::max(vision_rows, 0) * m2;
  const std::size_t cap = resolve_vram_budget(vram_budget);
  std::size_t usable = std::numeric_limits<std::size_t>::max();
  if (cuda::try_device_vram_info()) {
    usable = query_text_usable_bytes(0, cap);
  } else if (cap > 0) {
    const std::size_t raw = vram::budget_from_raw(cap);
    usable = (cap <= k_sub3gb_budget_bytes) ? raw / 2 : raw;
  }
  const Nvfp4Mode mode = detect_nvfp4_mode();
  const PassPlan p =
      make_pass_plan(cfg, precision, slot_bytes, rows, vision_rows, patches, cached_rows, 1, save_prefix, usable, mode);
  const std::size_t lm_work = measure_lm_work(cfg, precision, std::max(rows, 1), p.attn_chunk, p.mlp_chunk_rows, mode);
  return std::size_t(p.ring_slots) * slot_bytes +
         measure_pass_workspace(cfg, rows, vision_rows, patches, cached_rows, p, lm_work);
}

std::vector<__nv_bfloat16> encode(Encoder& e, const TokenBatch& batch, cudaStream_t stream) {
  if (batch.ids.empty()) return {};
  if (e.nvfp4_mode == Nvfp4Mode::bf16_dequant)
    perf::state().note("text_nvfp4_bf16_fallback", "non_blackwell_bf16_dequant");
  if (e.host.unpinned_reason) perf::state().note("text_weights_unpinned", e.host.unpinned_reason);
  const Config& cfg = e.cfg;
  const int rows = int(batch.ids.size());
  if (batch.pictures.size() != batch.grids.size() || batch.pictures.size() != batch.vision_spans.size()) {
    throw std::invalid_argument("text_encoder::encode: pictures, grids, and vision_spans sizes must match");
  }

  std::vector<float> default_positions;
  std::span<const float> pos_span = batch.positions;
  if (pos_span.empty()) {
    default_positions.resize(std::size_t(3) * rows);
    for (int axis = 0; axis < 3; ++axis) {
      for (int r = 0; r < rows; ++r) default_positions[std::size_t(axis) * rows + r] = float(r);
    }
    pos_span = default_positions;
  } else if (pos_span.size() != std::size_t(3) * rows) {
    throw std::invalid_argument("text_encoder::encode: positions length must equal 3 * rows");
  }

  Stack s;
  s.rows = rows;
  s.prefix_rows = 0;
  s.segments = {0, rows};
  std::vector<std::uint8_t> is_vision(std::size_t(rows), 0);
  for (std::size_t i = 0; i < batch.pictures.size(); ++i) {
    const auto [begin, end] = batch.vision_spans[i];
    const Grid& g = batch.grids[i];
    if (begin < 0 || begin > end || end > rows)
      throw std::invalid_argument("text_encoder::encode: vision span out of bounds");
    if (g.h <= 0 || g.w <= 0 || (g.h % cfg.spatial_merge) != 0 || (g.w % cfg.spatial_merge) != 0)
      throw std::invalid_argument("text_encoder::encode: invalid vision grid");
    const int expected = (g.h / cfg.spatial_merge) * (g.w / cfg.spatial_merge);
    if (end - begin != expected)
      throw std::invalid_argument("text_encoder::encode: vision span length != merged grid count");
    s.spans.push_back({batch.pictures[i], batch.pictures[i], g});
    for (int r = begin; r < end; ++r) {
      if (is_vision[std::size_t(r)])
        throw std::invalid_argument("text_encoder::encode: overlapping vision spans");
      is_vision[std::size_t(r)] = 1;
      s.vision.push_back(r);
    }
  }

  EmbedReader embeds(e);
  for (int r = 0; r < rows; ++r) {
    if (!is_vision[std::size_t(r)]) {
      s.text.push_back(r);
      embeds.append_row(batch.ids[std::size_t(r)], s.embeds);
    }
  }
  s.rope = rope(pos_span, rows, cfg);

  std::vector<__nv_bfloat16> empty_kv;
  PassOut pass = run_pass(e, e.arena, s, 0, empty_kv, false, batch.apply_final_norm, stream);
  if (e.plato_key) {
    std::vector<std::uint8_t> tags(std::size_t(rows), 1);
    for (int r = 0; r < rows; ++r)
      if (is_vision[std::size_t(r)]) tags[std::size_t(r)] = 0;
    return e.plato_key->project(pass.states, tags, stream, true);
  }
  return std::move(pass.states);
}

std::vector<__nv_bfloat16> encode_taps(Encoder& e, const TapBatch& batch, cudaStream_t stream) {
  const Config& cfg = e.cfg;
  if (e.plato_key) {
    throw std::invalid_argument("text_encoder::encode_taps: incompatible with plato_key");
  }
  if (batch.tap_layers.empty()) {
    throw std::invalid_argument("text_encoder::encode_taps: tap_layers must not be empty");
  }
  for (std::size_t i = 0; i < batch.tap_layers.size(); ++i) {
    const int layer = batch.tap_layers[i];
    if (layer < 0 || layer >= cfg.layers) {
      throw std::invalid_argument("text_encoder::encode_taps: tap layer out of range");
    }
    if (i > 0 && layer <= batch.tap_layers[i - 1]) {
      throw std::invalid_argument("text_encoder::encode_taps: tap_layers must be strictly increasing");
    }
  }
  if (batch.apply_final_norm_on_last && batch.tap_layers.back() != cfg.layers - 1) {
    throw std::invalid_argument("text_encoder::encode_taps: apply_final_norm_on_last requires tapping the last layer");
  }
  if (batch.ids.empty()) return {};
  if (e.nvfp4_mode == Nvfp4Mode::bf16_dequant)
    perf::state().note("text_nvfp4_bf16_fallback", "non_blackwell_bf16_dequant");
  if (e.host.unpinned_reason) perf::state().note("text_weights_unpinned", e.host.unpinned_reason);

  const int rows = int(batch.ids.size());
  std::vector<float> default_positions;
  std::span<const float> pos_span = batch.positions;
  if (pos_span.empty()) {
    default_positions.resize(std::size_t(3) * rows);
    for (int axis = 0; axis < 3; ++axis) {
      for (int r = 0; r < rows; ++r) default_positions[std::size_t(axis) * rows + r] = float(r);
    }
    pos_span = default_positions;
  } else if (pos_span.size() != std::size_t(3) * rows) {
    throw std::invalid_argument("text_encoder::encode_taps: positions length must equal 3 * rows");
  }

  Stack s;
  s.rows = rows;
  s.prefix_rows = 0;
  s.segments = {0, rows};
  s.text.reserve(static_cast<std::size_t>(rows));
  EmbedReader embeds(e);
  for (int r = 0; r < rows; ++r) {
    s.text.push_back(r);
    embeds.append_row(batch.ids[static_cast<std::size_t>(r)], s.embeds);
  }
  s.rope = rope(pos_span, rows, cfg);

  const int layer_limit = batch.tap_layers.back() + 1;
  const std::size_t cap_bytes = resolve_vram_budget(e.vram_budget);

  auto try_populate_lm_vram = [&]() -> bool {
    if (e.lm_vram_layers >= layer_limit && e.lm_vram.capacity() > 0) return true;
    if (!e.allow_vram_cache) return false;
    if (static_cast<std::size_t>(e.host.vision_piece_count + layer_limit) > e.host.pieces.copies.size()) return false;

    std::vector<std::size_t> offsets(static_cast<std::size_t>(layer_limit), 0);
    std::size_t total_lm = 0;
    for (int layer = 0; layer < layer_limit; ++layer) {
      offsets[static_cast<std::size_t>(layer)] = total_lm;
      const auto& copies = e.host.pieces.copies[static_cast<std::size_t>(e.host.vision_piece_count + layer)];
      std::size_t piece_end = 0;
      for (const Copy& c : copies) piece_end = std::max(piece_end, c.offset + c.bytes);
      total_lm += round_up(piece_end, 256);
    }
    constexpr std::size_t k_vram_cache_headroom = std::size_t(3) << 30;
    const std::size_t usable_all = query_text_usable_bytes(e.arena.capacity() + e.lm_vram.capacity(), cap_bytes);
    if (usable_all < vram::sat_add(total_lm, k_vram_cache_headroom)) {
      if (e.lm_vram.capacity() > 0) release_vram(e);
      return false;
    }

    try {
      release_vram(e);
      e.lm_vram.resize(total_lm);
      const bool from_mmap = e.file.has_value();
      if (!e.host.is_pinned() && !e.uploader) e.uploader = std::make_unique<PinnedUploader>();
      std::vector<DevCopy> dev_batch;
      for (int layer = 0; layer < layer_limit; ++layer) {
        std::byte* const dst = e.lm_vram.at(offsets[static_cast<std::size_t>(layer)]);
        const auto& copies = e.host.pieces.copies[static_cast<std::size_t>(e.host.vision_piece_count + layer)];
        if (e.host.is_pinned()) {
          for (const Copy& c : copies) {
            CUDA_CHECK(cudaMemcpyAsync(dst + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice, stream));
          }
        } else {
          dev_batch.clear();
          dev_batch.reserve(copies.size());
          for (const Copy& c : copies) {
            if (c.file) {
              const auto off = c.file->offset_of(c.host, c.bytes);
              if (!off) throw std::invalid_argument("qwen3vl: copy outside mapped file");
              dev_batch.push_back({dst + c.offset, {c.host, c.bytes, c.file, *off}});
            } else if (from_mmap) {
              dev_batch.push_back({dst + c.offset, e.file->slice(c.host, c.bytes)});
            } else {
              dev_batch.push_back({dst + c.offset, {c.host, c.bytes, nullptr, 0}});
            }
          }
          e.uploader->upload_batch(dev_batch, stream);
        }
      }
      if (!e.host.is_pinned() && e.uploader) e.uploader->drain();
      e.lm_vram_offsets = std::move(offsets);
      e.lm_vram_layers = layer_limit;
      log("text_weights",
          std::format("vram=resident gb={:.2f} layers={}", double(total_lm) / 1e9, layer_limit));
      return true;
    } catch (const std::exception&) {
      release_vram(e);
      return false;
    }
  };

  const bool use_lm_vram = try_populate_lm_vram();
  const std::size_t usable = query_text_usable_bytes(e.arena.capacity(), cap_bytes);
  PassPlan plan = make_pass_plan(cfg, e.host.precision, e.host.pieces.slot_bytes, s.rows, 0, 0, 0, 1, false, usable,
                                 e.nvfp4_mode);
  if (use_lm_vram) plan.ring_slots = 0;
  const Layout l = lay_out(e, s, 0, plan, batch.apply_final_norm_on_last);
  if (e.arena.capacity() < l.placed.peak || (cap_bytes > 0 && e.arena.capacity() > l.placed.peak)) {
    e.arena.resize(l.placed.peak);
  }
  const auto at = [&](int id) { return e.arena.at(l.placed.offsets[id]); };

  Bump idx = Bump::over(at(Layout::indices), l.slots[Layout::indices].bytes);
  const auto* segments = upload(s.segments, idx.alloc<std::int32_t>(s.segments.size()), stream);
  const auto* text = upload(s.text, idx.alloc<std::int32_t>(s.text.size()), stream);

  std::unique_ptr<Ring> pinned_ring;
  std::unique_ptr<Pieces> lm_only_pieces;
  int lm_piece_offset = e.host.vision_piece_count;
  if (!use_lm_vram && e.host.is_pinned()) {
    const auto begin_it = e.host.pieces.copies.begin() + e.host.vision_piece_count;
    lm_only_pieces = std::make_unique<Pieces>(
        Pieces{{begin_it, begin_it + layer_limit}, e.host.pieces.slot_bytes});
    pinned_ring = std::make_unique<Ring>(*lm_only_pieces, plan.ring_slots, at(Layout::ring), stream);
    pinned_ring->prefetch();
    lm_piece_offset = 0;
  }

  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const bf16_stage = reinterpret_cast<__nv_bfloat16*>(at(Layout::lm_work));
  scatter(Scatter::copy, h_ptr, upload(s.embeds, at(Layout::embeds), stream), text, int(s.text.size()), cfg.hidden,
          stream);

  const bool use_final_norm = batch.apply_final_norm_on_last && cfg.has_final_norm && !e.host.final_norm.empty();
  __nv_bfloat16* d_final_norm = nullptr;
  if (use_final_norm) {
    d_final_norm = reinterpret_cast<__nv_bfloat16*>(at(Layout::final_norm));
    CUDA_CHECK(cudaMemcpyAsync(d_final_norm, e.host.final_norm.data(), row_bytes_of(cfg), cudaMemcpyHostToDevice,
                               stream));
  }

  const std::size_t layer_elems = std::size_t(rows) * cfg.hidden;
  const std::size_t layer_bytes = layer_elems * sizeof(__nv_bfloat16);
  const std::size_t total_tap_bytes = batch.tap_layers.size() * layer_bytes;
  constexpr std::size_t k_max_tap_dev_bytes = std::size_t(128) << 20;
  constexpr std::size_t k_max_tap_d2h_bytes = std::size_t(16) << 20;

  Arena tap_dev;
  const bool stage_taps_on_dev = (total_tap_bytes > 0) && (total_tap_bytes <= k_max_tap_dev_bytes);
  if (stage_taps_on_dev) tap_dev.resize(total_tap_bytes);

  const std::size_t bounce_bytes = std::min(stage_taps_on_dev ? total_tap_bytes : layer_bytes, k_max_tap_d2h_bytes);
  if (bounce_bytes > 0 && (!e.d2h_stage || e.d2h_stage->size() < bounce_bytes)) {
    e.d2h_stage.reset();
    try {
      e.d2h_stage = try_pin(bounce_bytes, os::host_pin_headroom_bytes());
      if (e.d2h_stage && !e.d2h_stage->is_pinned()) e.d2h_stage.reset();
    } catch (const std::exception&) {
      e.d2h_stage.reset();
    }
    if (!e.d2h_stage) {
      perf::state().note("text_d2h_pageable", "pinned_alloc_failed");
    }
  }

  auto download_taps = [&](std::byte* dst_bytes, const std::byte* src_bytes, std::size_t bytes) {
    if (e.d2h_stage && e.d2h_stage->size() >= bounce_bytes) {
      for (std::size_t off = 0; off < bytes; off += bounce_bytes) {
        const std::size_t chunk = std::min(bounce_bytes, bytes - off);
        gpu::StreamSyncGuard d2h_guard{stream};
        CUDA_CHECK(cudaMemcpyAsync(e.d2h_stage->data(), src_bytes + off, chunk, cudaMemcpyDeviceToHost, stream));
        gpu::sync_download(stream);
        d2h_guard.dismiss();
        std::memcpy(dst_bytes + off, e.d2h_stage->data(), chunk);
      }
    } else {
      gpu::StreamSyncGuard d2h_guard{stream};
      CUDA_CHECK(cudaMemcpyAsync(dst_bytes, src_bytes, bytes, cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      d2h_guard.dismiss();
    }
  };

  std::vector<__nv_bfloat16> out(batch.tap_layers.size() * layer_elems);
  std::size_t tap_cursor = 0;
  const VisionOut empty_vout{};
  const std::vector<__nv_bfloat16> empty_ds;
  run_lm_layers(e, e.arena, l, s, 0, plan, empty_vout, segments, nullptr, nullptr, empty_ds, empty_ds, pinned_ring,
                lm_piece_offset, layer_limit, stream, [&](int layer) {
                  if (tap_cursor >= batch.tap_layers.size() || batch.tap_layers[tap_cursor] != layer) return;
                  __nv_bfloat16* tap_dst =
                      stage_taps_on_dev
                          ? (reinterpret_cast<__nv_bfloat16*>(tap_dev.at(0)) + tap_cursor * layer_elems)
                          : bf16_stage;
                  if (use_final_norm && layer == cfg.layers - 1) {
                    rms_norm_f32_to_bf16(h_ptr, d_final_norm, rows, cfg.hidden, cfg.rms_eps, tap_dst, stream);
                  } else {
                    to_bf16(h_ptr, tap_dst, layer_elems, stream);
                  }
                  if (!stage_taps_on_dev) {
                    download_taps(reinterpret_cast<std::byte*>(out.data() + tap_cursor * layer_elems),
                                  reinterpret_cast<const std::byte*>(bf16_stage), layer_bytes);
                  }
                  ++tap_cursor;
                });
  if (stage_taps_on_dev) {
    download_taps(reinterpret_cast<std::byte*>(out.data()), reinterpret_cast<const std::byte*>(tap_dev.at(0)),
                  total_tap_bytes);
  }
  return out;
}

Batch encode(Encoder& e, const Tokens& head, std::span<const Picture> sheets,
             std::span<const Tokens> clip_tokens, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix) {
  if (clips.empty()) throw std::invalid_argument("text_encoder::encode: clips must not be empty");
  if (clip_tokens.size() != clips.size())
    throw std::invalid_argument("text_encoder::encode: clip_tokens size != clips size");
  if (e.nvfp4_mode == Nvfp4Mode::bf16_dequant)
    perf::state().note("text_nvfp4_bf16_fallback", "non_blackwell_bf16_dequant");
  if (e.host.unpinned_reason) perf::state().note("text_weights_unpinned", e.host.unpinned_reason);

  const Config& cfg = e.cfg;
  const std::int32_t vision_end_id = require_token_id(e.tokenizer, "<|vision_end|>");
  const std::vector<std::uint8_t> prefix_vkeep =
      sheets.empty() ? std::vector<std::uint8_t>{} : build_prefix_vkeep(sheets, head, cfg.spatial_merge);
  const KeptRows prefix_kept = filter_rows(head, prefix_vkeep);
  std::vector<std::int32_t> prefix_vrows;
  kept_vision_meta(head, prefix_vkeep, vision_end_id, 0, prefix_vrows);

  const std::vector<std::pair<int, int>> head_grids = extract_grids(head);
  const std::uint64_t head_digest = sheets.empty() ? 0ull : sheet_pixel_digest(sheets);

  std::vector<std::vector<std::uint8_t>> clip_vkeeps;
  std::vector<KeptRows> clip_kept;
  clip_vkeeps.reserve(clips.size());
  clip_kept.reserve(clips.size());
  int widest = 0;
  bool any_capture = false;
  for (std::size_t i = 0; i < clips.size(); ++i) {
    clip_vkeeps.push_back(build_clip_vkeep(clips[i], clip_tokens[i], cfg.spatial_merge));
    clip_kept.push_back(filter_rows(clip_tokens[i], clip_vkeeps.back()));
    widest = std::max(widest, int(clip_kept.back().tags.size()));
    any_capture = any_capture || clips[i].capture_saliency;
  }

  const int prefix_rows = int(prefix_kept.tags.size());
  int total_patches = 0;
  for (const Grid& g : head.grids) total_patches += g.h * g.w;
  for (const Grid& g : clip_tokens[0].grids) total_patches += g.h * g.w;
  const int v_rows = int(prefix_vrows.size()) + int(clip_tokens[0].vision.size());
  const std::size_t usable = query_text_usable_bytes(e.arena.capacity(), resolve_vram_budget(e.vram_budget));
  const bool has_valid_cache = !sheets.empty() && cached && !cached->kv.empty() && cached->ids == head.ids &&
                               cached->vision_keep == prefix_vkeep && cached->grids == head_grids &&
                               cached->pixel_digest == head_digest;
  const bool want_full_kv = save_prefix || has_valid_cache || clips.size() > 1;
  const PassPlan pre_plan =
      make_pass_plan(cfg, e.host.precision, e.host.pieces.slot_bytes, prefix_rows + widest, v_rows, total_patches,
                     prefix_rows, clips.size(), want_full_kv, usable, e.nvfp4_mode);
  bool eff_save_prefix = save_prefix;
  bool allow_cached = true;
  if (prefix_rows > 0 && pre_plan.is_single_kv_slot) {
    eff_save_prefix = false;
    allow_cached = false;
    if (want_full_kv) perf::state().note("text_single_kv_slot", "vram_budget");
  }

  Batch out;
  const bool is_cached = sheets.empty() || (allow_cached && has_valid_cache);
  if (!sheets.empty() && is_cached) out.prefix = std::move(*cached);
  out.prefix.rows = prefix_rows;
  out.prefix.ids = head.ids;
  out.prefix.tags = prefix_kept.tags;
  out.prefix.vision_keep = prefix_vkeep;
  out.prefix.grids = head_grids;
  out.prefix.pixel_digest = head_digest;

  EmbedReader embeds(e);
  const bool can_reuse_kv = !pre_plan.is_single_kv_slot;
  const std::size_t step =
      any_capture ? 1 : clips_per_pass(e, out.prefix.rows, widest, clips.size(), eff_save_prefix || is_cached);

  for (std::size_t first = 0; first < clips.size(); first += step) {
    const bool computes_prefix = !is_cached && (first == 0 || !can_reuse_kv);
    Stack s;
    if (computes_prefix) {
      append_sheet_rows(s, head, cfg, sheets, embeds, prefix_vkeep);
      s.prefix_rows = s.rows;
    }
    s.segments.push_back(0);
    for (std::size_t c = first; c < std::min(first + step, clips.size()); ++c) {
      append_clip_rows(s, clip_tokens[c], cfg, clips[c], embeds, clip_vkeeps[c]);
      s.segments.push_back(s.rows - s.prefix_rows);
    }
    std::vector<std::int32_t> clip_vrows;
    if (clips[first].capture_saliency) {
      int prompt_begin = 0;
      kept_vision_meta(clip_tokens[first], clip_vkeeps[first], vision_end_id, out.prefix.rows, clip_vrows,
                       &prompt_begin);
      s.capture_saliency = true;
      s.capture_prompt_begin = prompt_begin;
      s.capture_clip_rows = int(clip_kept[first].tags.size());
    }
    const bool need_kv = can_reuse_kv && (eff_save_prefix || (first + step < clips.size()));
    const PassOut pass = run_pass(e, e.arena, s, out.prefix.rows, out.prefix.kv, need_kv, false, stream);
    if (first == 0 && computes_prefix) {
      const std::span<const __nv_bfloat16> prefix_raw(pass.states.data(), std::size_t(s.prefix_rows) * cfg.hidden);
      out.prefix.states = e.plato_key ? e.plato_key->project(prefix_raw, out.prefix.tags, stream, true)
                                      : std::vector<__nv_bfloat16>(prefix_raw.begin(), prefix_raw.end());
    }
    for (std::size_t c = first, k = 0; c < std::min(first + step, clips.size()); ++c, ++k) {
      Prompt p;
      p.states = out.prefix.states;
      p.tags = out.prefix.tags;
      const std::size_t kept_n = clip_kept[c].tags.size();
      const std::span<const __nv_bfloat16> clip_raw(
          pass.states.data() + std::size_t(s.prefix_rows + s.segments[k]) * cfg.hidden,
          kept_n * std::size_t(cfg.hidden));
      if (e.plato_key) {
        const std::vector<__nv_bfloat16> clip_proj =
            e.plato_key->project(clip_raw, clip_kept[c].tags, stream, out.prefix.rows == 0);
        p.states.insert(p.states.end(), clip_proj.begin(), clip_proj.end());
      } else {
        p.states.insert(p.states.end(), clip_raw.begin(), clip_raw.end());
      }
      p.tags.insert(p.tags.end(), clip_kept[c].tags.begin(), clip_kept[c].tags.end());
      p.keep = join_keep(prefix_kept, clip_kept[c]);
      if (clips[c].capture_saliency && k == 0) {
        p.attn_l24 = pass.attn_l24;
        p.attn_l40 = pass.attn_l40;
        p.vision_rows = prefix_vrows;
        p.sheet_vision_count = int(prefix_vrows.size());
        p.vision_rows.insert(p.vision_rows.end(), clip_vrows.begin(), clip_vrows.end());
      }
      out.prompts.push_back(std::move(p));
    }
  }
  if (!save_prefix) out.prefix.kv.clear();
  return out;
}

}
