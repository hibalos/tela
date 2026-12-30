#include "models/h3/step_head.h"

#include "core/log.h"
#include "models/common/sampler.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/h3/kernels/dwd_kernels.h"
#include "models/h3/lora_policy.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::model {
namespace {

static_assert(video_in >= audio_in);

basis::Meta validate_basis(const Safetensors& st, const std::filesystem::path& path,
                           std::span<const basis::StreamSpec> streams, float strength) {
  basis::validate_streams(st, path, streams, strength);
  return basis::parse_meta(st, path);
}

void fail_duplicate_basis(const std::filesystem::path& a, const std::filesystem::path& b) {
  throw std::runtime_error(std::format("conflicting AnyFlow 2.0 basis heads: {} and {} (only one active)",
                                       a.filename().string(), b.filename().string()));
}

void check_basis_lora_gates(const lora::File& file) {
  if (file.sigma.active() || file.blocks.active) {
    throw std::runtime_error(std::format(
        "AnyFlow 2.0 basis-head LoRA ({}) does not support :sigma= or :blocks= gating",
        file.path.filename().string()));
  }
}

void check_head_conflicts(const std::filesystem::path& ckpt_path, int pdd_steps, bool ckpt_basis,
                          const std::filesystem::path& basis_lora, const std::filesystem::path& dwd_adapter = {},
                          const std::filesystem::path& overlay = {}) {
  if (pdd_steps > 1 && ckpt_basis)
    throw std::runtime_error(std::format("{}: checkpoint contains both PDD multi-head and AnyFlow 2.0 basis_proj",
                                         ckpt_path.string()));
  const bool has_overlay = !dwd_adapter.empty() || !overlay.empty();
  const std::string ov = has_overlay ? (dwd_adapter.empty() ? overlay : dwd_adapter).filename().string() : "";
  if (!basis_lora.empty()) {
    const std::string name = basis_lora.filename().string();
    if (pdd_steps > 1)
      throw std::runtime_error(std::format("AnyFlow 2.0 LoRA ({}) cannot be combined with PDD multi-head (pdd_steps={})",
                                           name, pdd_steps));
    if (ckpt_basis)
      throw std::runtime_error(std::format("AnyFlow 2.0 LoRA ({}) cannot stack on checkpoint that already embeds basis heads",
                                           name));
    if (has_overlay)
      throw std::runtime_error(std::format("AnyFlow 2.0 LoRA ({}) cannot be combined with overlay / --dwd-adapter ({})",
                                           name, ov));
  } else if (ckpt_basis && has_overlay) {
    throw std::runtime_error(std::format("{}: AnyFlow 2.0 checkpoint cannot be combined with overlay / --dwd-adapter ({})",
                                         ckpt_path.filename().string(), ov));
  }
}

PddBlend blend_on_grid(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
  if (pdd_steps < 1) throw std::runtime_error("pdd_span: pdd_steps must be positive");
  const int gsz = std::min(pdd_steps + 1, int(grid.size()));
  if (gsz < 2) throw std::runtime_error("pdd_span: grid needs at least 2 sigmas");
  const int bins = gsz - 1;
  const double hi = double(sigma);
  const double lo = double(sigma_next);

  double total = 0.0;
  for (int k = 0; k < bins; ++k) {
    const double ov = std::min(hi, double(grid[std::size_t(k)])) - std::max(lo, double(grid[std::size_t(k + 1)]));
    if (ov > 0.0) total += ov;
  }

  if (!(total > 0.0)) {
    const double mid = 0.5 * (hi + lo);
    int pick = bins - 1;
    if (mid >= double(grid[0])) {
      pick = 0;
    } else {
      for (int k = 0; k < bins; ++k) {
        if (mid >= double(grid[std::size_t(k + 1)])) {
          pick = k;
          break;
        }
      }
    }
    return {.start = pick, .count = 1, .weights = {1.f}};
  }

  constexpr double k_rel_eps = 1e-4;
  const double min_ov = std::min(total * k_rel_eps, total / double(bins + 1));
  int start = -1, stop = 0;
  for (int k = 0; k < bins; ++k) {
    const double ov = std::min(hi, double(grid[std::size_t(k)])) - std::max(lo, double(grid[std::size_t(k + 1)]));
    if (ov > min_ov) {
      if (start < 0) start = k;
      stop = k + 1;
    }
  }
  const int count = stop - start;
  if (count > 64) throw std::runtime_error("pdd: span count exceeds max 64");
  PddBlend out{.start = start, .count = count};
  if (count == 1) return out;
  std::array<double, 64> ovs{};
  double kept = 0.0;
  for (int i = 0; i < count; ++i) {
    const int k = start + i;
    const double ov =
        std::max(0.0, std::min(hi, double(grid[std::size_t(k)])) - std::max(lo, double(grid[std::size_t(k + 1)])));
    ovs[std::size_t(i)] = ov;
    kept += ov;
  }
  for (int i = 0; i < count; ++i) out.weights[std::size_t(i)] = float(ovs[std::size_t(i)] / kept);
  return out;
}

}

std::size_t StepHead::dyn_weight_elems() const noexcept { return is_dynamic() ? std::size_t(video_in) * hidden : 0; }
std::size_t StepHead::dyn_bias_elems() const noexcept { return has_output_head() && kind == HeadKind::pdd ? std::size_t(video_in) : 0; }
std::size_t StepHead::scratch_bytes() const noexcept {
  if (!has_output_head() || kind != HeadKind::horizon_basis) return 0;
  return std::max(basis::scratch_bytes(video_basis.out_dim, video_basis.rank, video_basis.basis_count),
                  basis::scratch_bytes(audio_basis.out_dim, audio_basis.rank, audio_basis.basis_count));
}

std::array<basis::StreamSpec, 2> basis_streams(bool require_audio) noexcept {
  return {{{k_video_basis_stem, video_in, hidden, true}, {k_audio_basis_stem, audio_in, hidden, require_audio}}};
}

PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows, std::int64_t audio_out_rows) {
  PddConfig out;
  if (!config_json.empty()) {
    const nlohmann::json root = nlohmann::json::parse(config_json);
    const nlohmann::json& node =
        root.is_object() && root.contains("transformer") && root.at("transformer").is_object() ? root.at("transformer") : root;
    if (node.is_object()) {
      if (node.contains("pdd_steps") && !node.at("pdd_steps").is_null()) out.steps = node.at("pdd_steps").get<int>();
      if (node.contains("pdd_sigmas") && node.at("pdd_sigmas").is_array())
        for (const auto& v : node.at("pdd_sigmas")) out.sigmas.push_back(v.get<float>());
    }
  }
  if (out.steps < 1) throw std::runtime_error("pdd: pdd_steps must be at least 1");
  if (out.steps == 1 && out.sigmas.size() >= 3) out.steps = int(out.sigmas.size()) - 1;
  auto infer = [](std::int64_t rows, int unit, std::string_view name) {
    if (rows % unit != 0)
      throw std::runtime_error(std::format("pdd: final_layer.{} rows ({}) is not a multiple of {}", name, rows, unit));
    return int(rows / unit);
  };
  if (video_out_rows > 0) {
    const int n = infer(video_out_rows, video_in, "video_out");
    if (out.steps == 1 && n > 1) out.steps = n;
    else if (n != out.steps)
      throw std::runtime_error(std::format("pdd: pdd_steps ({}) disagrees with video_out rows ({})", out.steps, video_out_rows));
  }
  if (audio_out_rows > 0) {
    const int n = infer(audio_out_rows, audio_in, "audio_out");
    if (n == 1 || (out.steps > 1 && n == out.steps)) out.audio_steps = n;
    else
      throw std::runtime_error(std::format("pdd: audio_out rows ({}) disagrees with pdd_steps ({})", audio_out_rows, out.steps));
  }
  if (!out.sigmas.empty()) {
    if (int(out.sigmas.size()) != out.steps + 1)
      throw std::runtime_error(std::format("pdd: pdd_sigmas has {} values, need {}", out.sigmas.size(), out.steps + 1));
    for (std::size_t i = 1; i < out.sigmas.size(); ++i)
      if (!(out.sigmas[i] < out.sigmas[i - 1])) throw std::runtime_error("pdd: pdd_sigmas must strictly decrease");
  }
  return out;
}

std::vector<float> pdd_grid(int pdd_steps, float flow_shift) {
  if (pdd_steps < 1) throw std::runtime_error("pdd_grid: pdd_steps must be positive");
  std::vector<float> grid(std::size_t(pdd_steps) + 1);
  const float shift = flow_shift > 0.f ? flow_shift : 1.f;
  for (int k = 0; k <= pdd_steps; ++k)
    grid[std::size_t(k)] = shift_sigma(float(pdd_steps - k) / float(pdd_steps), 1.f, shift);
  return grid;
}

PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
  const PddBlend blend = blend_on_grid(grid, pdd_steps, sigma, sigma_next);
  return {blend.start, blend.start + blend.count};
}

PddBlend plan_pdd_blend(std::span<const float> pdd_sigmas, int pdd_steps, float cur_v, float next_v,
                        float shift_from, float shift_to) {
  const bool shifted = shift_from > 0.f && shift_to > 0.f && shift_to != shift_from;
  const float cur = shifted ? shift_sigma(cur_v, shift_from, shift_to) : cur_v;
  const float next = shifted ? shift_sigma(next_v, shift_from, shift_to) : next_v;
  std::vector<float> owned;
  std::span<const float> grid = pdd_sigmas;
  if (int(pdd_sigmas.size()) < pdd_steps + 1) {
    owned = pdd_grid(pdd_steps, shifted ? shift_to : shift_from);
    grid = owned;
  } else if (shifted) {
    owned.resize(pdd_sigmas.size());
    for (std::size_t i = 0; i < pdd_sigmas.size(); ++i) owned[i] = shift_sigma(pdd_sigmas[i], shift_from, shift_to);
    grid = owned;
  }
  return blend_on_grid(grid, pdd_steps, cur, next);
}

PddConfig probe_checkpoint_pdd(const Safetensors& ckpt, bool& has_audio) {
  const std::string root(detect_h3_root(ckpt));
  has_audio = ckpt.has(root + "audio_patch_proj.weight");
  auto rows_of = [&](std::string_view rel) -> std::int64_t {
    const std::string full = root + std::string(rel);
    return ckpt.has(full) && ckpt.at(full).shape.size() == 2 ? ckpt.at(full).shape[0] : 0;
  };
  const auto it = ckpt.metadata().find("config");
  return parse_pdd_config(it != ckpt.metadata().end() ? std::string_view(it->second) : std::string_view{},
                          rows_of("final_layer.video_out.weight"), rows_of("final_layer.audio_out.weight"));
}

void validate_head_compat(const Safetensors& ckpt, const std::filesystem::path& checkpoint,
                          std::span<const lora::File> eff_loras, const std::filesystem::path& dwd_adapter,
                          const std::filesystem::path& overlay) {
  if (!dwd_adapter.empty()) {
    if (is_unpruned_adaln_checkpoint(ckpt)) {
      throw std::runtime_error(std::format(
          "{}: --dwd-adapter ({}) requires a pruned H3 checkpoint; use a pruned checkpoint or convert via `tela quantize`",
          checkpoint.filename().string(), dwd_adapter.filename().string()));
    }
    const int ckpt_curve_dim = probe_checkpoint_curve_dim(ckpt, checkpoint);
    if (ckpt_curve_dim != dwd::k_t_dim) {
      throw std::runtime_error(std::format(
          "{}: --dwd-adapter ({}) requires AdaLN curve rank {} but DiT checkpoint has adaln_t_table rank {}",
          checkpoint.filename().string(), dwd_adapter.filename().string(), dwd::k_t_dim, ckpt_curve_dim));
    }
  }
  bool has_audio = true;
  const PddConfig pdd = probe_checkpoint_pdd(ckpt, has_audio);
  const auto streams = basis_streams(has_audio);
  const bool ckpt_basis = basis::has_any_stream(ckpt, streams);
  check_head_conflicts(checkpoint, pdd.steps, ckpt_basis, {}, dwd_adapter, overlay);
  if (ckpt_basis) (void)validate_basis(ckpt, checkpoint, streams, 1.f);
  std::filesystem::path basis_lora;
  for (const lora::File& f : eff_loras) {
    if (!std::isfinite(f.strength)) throw std::runtime_error(f.path.string() + ": non-finite LoRA strength");
    if (f.strength == 0.f) continue;
    const Safetensors st(f.path);
    if (!basis::has_any_stream(st, streams)) continue;
    check_basis_lora_gates(f);
    (void)validate_basis(st, f.path, streams, f.strength);
    if (!basis_lora.empty()) fail_duplicate_basis(basis_lora, f.path);
    basis_lora = f.path;
  }
  check_head_conflicts(checkpoint, pdd.steps, ckpt_basis, basis_lora, dwd_adapter, overlay);
}

void validate_head_compat(const std::filesystem::path& checkpoint, std::span<const lora::File> eff_loras,
                          const std::filesystem::path& dwd_adapter, const std::filesystem::path& overlay) {
  const Safetensors ckpt(checkpoint);
  validate_head_compat(ckpt, checkpoint, eff_loras, dwd_adapter, overlay);
}

std::optional<BasisSource> find_basis_source(const lora::Stack& stack, std::optional<lora::Apply> filter,
                                             bool require_audio) {
  const auto streams = basis_streams(require_audio);
  std::optional<BasisSource> found;
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    const lora::File& f = stack.files[i];
    if (filter && f.apply != *filter) continue;
    if (!std::isfinite(f.strength)) throw std::runtime_error(f.path.string() + ": non-finite LoRA strength");
    if (f.strength == 0.f || !basis::has_any_stream(stack.maps[i], streams)) continue;
    check_basis_lora_gates(f);
    if (found) fail_duplicate_basis(found->path, f.path);
    found = BasisSource{&stack.maps[i], f.path, f.strength};
  }
  return found;
}

std::optional<BasisSource> resolve_folded_basis(const Safetensors& ckpt, const std::filesystem::path& ckpt_path,
                                                const lora::Stack& stack, int pdd_steps, bool has_audio) {
  const bool ckpt_basis = basis::has_any_stream(ckpt, basis_streams(has_audio));
  const auto fold_basis = find_basis_source(stack, lora::Apply::fold, has_audio);
  check_head_conflicts(ckpt_path, pdd_steps, ckpt_basis, fold_basis ? fold_basis->path : std::filesystem::path{});
  if (fold_basis) return fold_basis;
  return ckpt_basis ? std::optional<BasisSource>{BasisSource{&ckpt, ckpt_path, 1.f}} : std::nullopt;
}

std::optional<BasisSource> resolve_branch_basis(const lora::Stack& stack, const StepHead& head, bool has_audio) {
  const auto branch = find_basis_source(stack, lora::Apply::branch, has_audio);
  if (!branch) return std::nullopt;
  check_head_conflicts({}, head.kind == HeadKind::pdd ? head.pdd_steps : 1, head.basis_in_main_heap, branch->path);
  (void)validate_basis(*branch->file, branch->path, basis_streams(has_audio), branch->strength);
  return branch;
}

void load_basis_head(const BasisSource& src, Heap& dst_heap, bool has_audio, StepHead& head, bool in_main_heap,
                     cudaStream_t stream, PinnedUploader* uploader) {
  const auto streams = basis_streams(has_audio);
  const basis::Meta meta = validate_basis(*src.file, src.path, streams, src.strength);
  const auto active = std::span<const basis::StreamSpec>(streams).subspan(0, has_audio ? 2 : 1);
  const std::size_t bytes = basis::factor_bytes(*src.file, active);
  const auto factors =
      basis::load_factors(*src.file, src.path, active, src.strength, dst_heap.alloc(bytes, 256), stream, uploader);
  head.kind = HeadKind::horizon_basis;
  head.basis_kind = meta.kind;
  head.video_basis = factors[0];
  head.audio_basis = (has_audio && factors.size() > 1) ? factors[1] : basis::Factors{};
  head.basis_in_main_heap = in_main_heap;
  head.default_final_step_scale = meta.final_step_scale;
  head.default_steps = meta.default_steps;
  log("anyflow2",
      std::format("loaded horizon basis head: basis={} rank={} v_scale={:.3f} a_scale={:.3f} heap={} ({:.2f} MiB)",
                  head.video_basis.basis_count, head.video_basis.rank, head.video_basis.scale,
                  has_audio ? head.audio_basis.scale : 0.f, in_main_heap ? "main" : "branch",
                  double(bytes) / (1024.0 * 1024.0)));
}

HeadView select_head(const StepHead& head, bool is_audio, const StepInterval& iv, const HeadScratch& scratch,
                     cudaStream_t stream) {
  const __nv_bfloat16* base_w = is_audio ? head.audio_w : head.video_w;
  const float* base_b = is_audio ? head.audio_b : head.video_b;
  const int out_dim = is_audio ? audio_in : video_in;
  if (head.kind == HeadKind::plain) return {base_w, base_b};

  if (head.kind == HeadKind::pdd) {
    const int steps = is_audio ? head.pdd_audio_steps : head.pdd_steps;
    if (steps <= 1) return {base_w, base_b};
    const PddBlend blend = plan_pdd_blend(head.pdd_sigmas, steps, iv.sigma, iv.sigma_next, iv.shift_from, iv.shift_to);
    const std::size_t one_w = std::size_t(out_dim) * hidden, one_b = std::size_t(out_dim);
    if (blend.count == 1)
      return {base_w + std::size_t(blend.start) * one_w, base_b + std::size_t(blend.start) * one_b};
    if (!scratch.dyn_w || !scratch.dyn_b)
      throw std::invalid_argument("select_head: PDD multi-bin blend requires dyn_w and dyn_b scratch");
    embed::blend_pdd_head_gpu(base_w, base_b, one_w, one_b, blend.start, blend.count, blend.weights.data(),
                              scratch.dyn_w, scratch.dyn_b, stream);
    return {scratch.dyn_w, scratch.dyn_b};
  }

  const basis::Factors& f = is_audio ? head.audio_basis : head.video_basis;
  if (!f.a || !f.b) return {base_w, base_b};
  if (!scratch.dyn_w) throw std::invalid_argument("select_head: horizon_basis requires dyn_w scratch");
  float stack_c[256];
  std::vector<float> heap_c(f.basis_count > 256 ? std::size_t(f.basis_count) : 0);
  const std::span<float> c =
      f.basis_count <= 256 ? std::span(stack_c, std::size_t(f.basis_count)) : std::span(heap_c);
  const float base_scale = basis::coeffs(head.basis_kind, iv.sigma, iv.sigma_next, iv.shift_from, c, iv.shift_to);
  basis::materialize(base_w, f, c, base_scale, scratch.dyn_w, scratch.scratch, scratch.scratch_bytes, stream);
  return {scratch.dyn_w, base_b};
}

}
