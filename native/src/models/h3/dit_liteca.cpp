#include "models/h3/dit_liteca.h"

#include "core/check.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/common/sampler.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/kernels/liteca_gate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>

namespace tela::model {
namespace {

constexpr int k_h3_modules = 2 * block_count;
constexpr int k_h3_adaln_rows = 6 * modalities * hidden;

void sample_curve_host(const float* table, int rank, float t, double* out) noexcept {
  const float pos = std::clamp(t, 0.f, 1.f) * float(curve_rows - 1);
  const int low = std::min(int(std::floor(pos)), curve_rows - 2);
  const float w = pos - float(low);
  const std::size_t width = static_cast<std::size_t>(rank);
  for (int c = 0; c < rank; ++c) {
    const float start = table[std::size_t(low) * width + c];
    const float end = table[std::size_t(low + 1) * width + c];
    const float val = std::fabs(w) < 0.5f ? start + w * (end - start) : end - (end - start) * (1.f - w);
    out[c] = double(val);
  }
}

struct VaSlice {
  int va_begin = 0;
  int a_rows = 0;
  int v_rows = 0;
};

VaSlice inspect_va_slice(const layout::Layout& lay) {
  const auto text = std::find_if(lay.segments.begin(), lay.segments.end(),
                                 [](const layout::Segment& s) { return s.kind == layout::Kind::text; });
  const auto video = std::find_if(lay.segments.begin(), lay.segments.end(),
                                  [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  const auto audio = std::find_if(lay.segments.begin(), lay.segments.end(),
                                  [](const layout::Segment& s) { return s.kind == layout::Kind::audio; });
  TELA_CHECK(text != lay.segments.end() && video != lay.segments.end(),
             "liteca: layout missing text or video segment");
  const int text_rows = text->end - text->begin;
  const int a_rows = audio != lay.segments.end() ? (audio->end - audio->begin) : 0;
  const int v_rows = video->end - video->begin;
  if (a_rows > 0) {
    TELA_CHECK(lay.engine_row[audio->begin] == text_rows,
               "liteca: audio segment is not contiguous after text segment");
  }
  TELA_CHECK(lay.engine_row[video->begin] == text_rows + a_rows,
             "liteca: video segment is not contiguous after audio segment");
  TELA_CHECK(text_rows + a_rows + v_rows <= lay.rows, "liteca: VA slice exceeds layout rows");
  return {text_rows, a_rows, v_rows};
}

liteca::Config make_h3_config(int steps, int k_rank, bool has_cfg, bool host_history) noexcept {
  liteca::Schedule sched = liteca::default_schedule(steps);
  if (k_rank > 0) sched.k_rank = k_rank;
  return {
      .num_modules = k_h3_modules,
      .num_modalities = 2,
      .hidden = hidden,
      .steps = steps,
      .branches = has_cfg ? 2 : 1,
      .max_out_dim = std::max(video_in, audio_in),
      .schedule = sched,
      .host_history = host_history,
  };
}

liteca::ModalityLayout make_h3_modality_layout(int a_rows, int v_rows) noexcept {
  liteca::ModalityLayout ml{};
  ml.num_modalities = 2;
  if (a_rows > 0) ml.slices[std::size_t(ml.count++)] = {0, a_rows, 1};
  if (v_rows > 0) ml.slices[std::size_t(ml.count++)] = {a_rows, a_rows + v_rows, 0};
  return ml;
}

}

void read_model_tensor_to_host(const Model& model, const void* ptr, std::size_t bytes, void* host_dst,
                               PinnedUploader* uploader, cudaStream_t stream) {
  std::size_t off = 0;
  const Heap& owner = detail::heap_contains(model.branch_heap, ptr, bytes, off) ? model.branch_heap : model.heap;
  detail::read_heap_to_host(owner, ptr, bytes, host_dst, uploader, stream);
}

liteca::Basis build_h3_basis(const Model& model, const Request& request, int k_rank, bool has_audio,
                             cudaStream_t stream) {
  const int steps = int(request.sigmas.size()) - 1;
  TELA_CHECK(steps >= 2 && k_rank >= 1 && k_rank <= liteca::k_max_rank, "liteca::build_h3_basis: invalid steps or k_rank");
  TELA_CHECK(model.weights.curve_table != nullptr, "liteca::build_h3_basis: missing curve_table");

  PinnedUploader* shared_up =
      model.heap.stream_uploader() ? model.heap.stream_uploader() : model.branch_heap.stream_uploader();
  std::optional<PinnedUploader> local_up;
  if (!shared_up && (model.resident_blocks < block_count || model.heap.is_parked() || model.branch_heap.is_parked())) {
    local_up.emplace("liteca_basis_read", std::size_t(4) << 20, 1);
    shared_up = &*local_up;
  }

  const int rank = model.weights.curve_dim;
  TELA_CHECK(rank >= 1 && rank <= hidden, "liteca::build_h3_basis: invalid curve_dim");
  const std::size_t rank_u = static_cast<std::size_t>(rank);

  std::vector<float> curve_table(std::size_t(curve_rows) * rank_u);
  read_model_tensor_to_host(model, model.weights.curve_table, curve_table.size() * sizeof(float), curve_table.data(),
                            shared_up, stream);

  std::array<std::vector<double>, 2> dc;
  dc[0].assign(std::size_t(steps) * rank_u, 0.0);
  dc[1].assign(std::size_t(steps) * rank_u, 0.0);
  std::vector<double> mean_v(rank_u, 0.0), mean_a(rank_u, 0.0);
  std::vector<double> cv(rank_u, 0.0), ca(rank_u, 0.0);
  for (int t = 0; t < steps; ++t) {
    const float sigma_v = std::max(request.sigmas[std::size_t(t)], 1e-6f);
    const float t_v = 1.f - sigma_v;
    const float t_a = 1.f - shift_sigma(sigma_v, request.shift_video, request.shift_audio);
    sample_curve_host(curve_table.data(), rank, t_v, cv.data());
    sample_curve_host(curve_table.data(), rank, t_a, ca.data());
    for (int c = 0; c < rank; ++c) {
      const std::size_t cu = static_cast<std::size_t>(c);
      dc[0][std::size_t(t) * rank_u + cu] = cv[cu];
      dc[1][std::size_t(t) * rank_u + cu] = ca[cu];
      mean_v[cu] += cv[cu];
      mean_a[cu] += ca[cu];
    }
  }
  const double inv_t = 1.0 / double(steps);
  for (int c = 0; c < rank; ++c) {
    const std::size_t cu = static_cast<std::size_t>(c);
    mean_v[cu] *= inv_t;
    mean_a[cu] *= inv_t;
    for (int t = 0; t < steps; ++t) {
      dc[0][std::size_t(t) * rank_u + cu] -= mean_v[cu];
      dc[1][std::size_t(t) * rank_u + cu] -= mean_a[cu];
    }
  }

  const bool mod_active[2] = {!detail::is_video_locked(request), has_audio && !detail::is_audio_forced(request)};
  constexpr int k_tag_for_mod[2] = {0, 2};
  constexpr int k_chunk_for_sub[2] = {2, 5};
  const std::size_t gate_slice_elems = std::size_t(hidden) * rank_u;

  std::vector<__nv_bfloat16> adaln_buf(std::size_t(k_h3_adaln_rows) * rank_u);
  std::vector<__nv_bfloat16> gate_w(std::size_t(k_h3_modules) * 2 * gate_slice_elems);
  std::array<std::vector<double>, 2> m_cov;
  m_cov[0].assign(rank_u * rank_u, 0.0);
  m_cov[1].assign(rank_u * rank_u, 0.0);
  std::vector<double> wv(rank_u, 0.0);

  for (int blk = 0; blk < block_count; ++blk) {
    const Block& b = model.weights.blocks[std::size_t(blk)];
    TELA_CHECK(b.adaln != nullptr, "liteca::build_h3_basis: missing block adaln weights");
    read_model_tensor_to_host(model, b.adaln, adaln_buf.size() * sizeof(__nv_bfloat16), adaln_buf.data(), shared_up,
                              stream);
    for (int sub = 0; sub < 2; ++sub) {
      const int m_idx = 2 * blk + sub;
      const int chunk = k_chunk_for_sub[sub];
      for (int mod = 0; mod < 2; ++mod) {
        const std::size_t row0 = std::size_t(k_tag_for_mod[mod] * 6 + chunk) * hidden;
        const __nv_bfloat16* src = adaln_buf.data() + row0 * rank_u;
        __nv_bfloat16* dst = gate_w.data() + (std::size_t(m_idx) * 2 + std::size_t(mod)) * gate_slice_elems;
        if (!mod_active[mod]) {
          std::memset(dst, 0, gate_slice_elems * sizeof(__nv_bfloat16));
          continue;
        }
        std::memcpy(dst, src, gate_slice_elems * sizeof(__nv_bfloat16));
        double* cov = m_cov[std::size_t(mod)].data();
        for (int d = 0; d < hidden; ++d) {
          const __nv_bfloat16* row_src = src + std::size_t(d) * rank_u;
          for (int c = 0; c < rank; ++c) wv[std::size_t(c)] = double(__bfloat162float(row_src[c]));
          for (int c1 = 0; c1 < rank; ++c1) {
            const double w1 = wv[std::size_t(c1)];
            double* cov_row = cov + std::size_t(c1) * rank_u;
            for (int c2 = c1; c2 < rank; ++c2) cov_row[c2] += w1 * wv[std::size_t(c2)];
          }
        }
      }
    }
  }
  for (int mod = 0; mod < 2; ++mod) {
    if (!mod_active[mod]) continue;
    double* cov = m_cov[std::size_t(mod)].data();
    for (int c1 = 0; c1 < rank; ++c1)
      for (int c2 = c1 + 1; c2 < rank; ++c2)
        cov[std::size_t(c2) * rank_u + std::size_t(c1)] = cov[std::size_t(c1) * rank_u + std::size_t(c2)];
  }

  std::vector<double> gram(std::size_t(steps) * std::size_t(steps), 0.0);
  std::vector<double> tmp(rank_u, 0.0);
  for (int mod = 0; mod < 2; ++mod) {
    if (!mod_active[mod]) continue;
    const double* cov = m_cov[std::size_t(mod)].data();
    const double* dc_mod = dc[std::size_t(mod)].data();
    for (int t1 = 0; t1 < steps; ++t1) {
      const double* dc1 = dc_mod + std::size_t(t1) * rank_u;
      for (int c1 = 0; c1 < rank; ++c1) {
        double s = 0.0;
        const double* cov_row = cov + std::size_t(c1) * rank_u;
        for (int c2 = 0; c2 < rank; ++c2) s += cov_row[c2] * dc1[c2];
        tmp[std::size_t(c1)] = s;
      }
      for (int t2 = t1; t2 < steps; ++t2) {
        const double* dc2 = dc_mod + std::size_t(t2) * rank_u;
        double g = 0.0;
        for (int c = 0; c < rank; ++c) g += tmp[std::size_t(c)] * dc2[c];
        gram[std::size_t(t1) * steps + t2] += g;
      }
    }
  }
  for (int t1 = 0; t1 < steps; ++t1)
    for (int t2 = t1 + 1; t2 < steps; ++t2) gram[std::size_t(t2) * steps + t1] = gram[std::size_t(t1) * steps + t2];

  liteca::GramFactor gf = liteca::factor_gram_basis(std::move(gram), steps, k_rank);

  liteca::Basis out;
  out.steps = steps;
  out.feature_dim = k_h3_modules * 2 * hidden;
  out.k_rank = k_rank;
  out.live_rank = gf.live_rank;
  out.alpha = std::move(gf.alpha);
  out.weights_bf16.assign(std::size_t(k_h3_modules) * std::size_t(k_rank) * 2 * hidden, __float2bfloat16_rn(0.f));

  std::vector<double> p_proj(std::size_t(out.live_rank) * 2 * rank_u, 0.0);
  auto p_proj_at = [&](int k, int mod) -> double* {
    return p_proj.data() + (std::size_t(k) * 2 + std::size_t(mod)) * rank_u;
  };
  for (int k = 0; k < out.live_rank; ++k) {
    const double* pk = gf.proj.data() + std::size_t(k) * std::size_t(steps);
    for (int t = 0; t < steps; ++t) {
      for (int mod = 0; mod < 2; ++mod) {
        if (!mod_active[mod]) continue;
        double* dst_p = p_proj_at(k, mod);
        const double* dc_row = dc[std::size_t(mod)].data() + std::size_t(t) * rank_u;
        for (int c = 0; c < rank; ++c) dst_p[c] += pk[t] * dc_row[c];
      }
    }
  }

  for (int m = 0; m < k_h3_modules; ++m) {
    for (int k = 0; k < out.live_rank; ++k) {
      for (int mod = 0; mod < 2; ++mod) {
        if (!mod_active[mod]) continue;
        const double* proj_row = p_proj_at(k, mod);
        const __nv_bfloat16* src = gate_w.data() + (std::size_t(m) * 2 + std::size_t(mod)) * gate_slice_elems;
        __nv_bfloat16* dst = out.weights_bf16.data() +
                             ((std::size_t(m) * std::size_t(k_rank) + std::size_t(k)) * 2 + std::size_t(mod)) * hidden;
        for (int d = 0; d < hidden; ++d) {
          const __nv_bfloat16* row_src = src + std::size_t(d) * rank_u;
          double acc = 0.0;
          for (int c = 0; c < rank; ++c) acc += proj_row[c] * double(__bfloat162float(row_src[c]));
          dst[d] = __float2bfloat16_rn(float(acc));
        }
      }
    }
  }
  out.active_modules = liteca::compute_active_modules(out.weights_bf16, k_h3_modules, k_rank, 2, hidden);
  return out;
}

std::size_t liteca_vram_bytes(int m_va, int k_rank, bool has_cfg, bool host_history) noexcept {
  return liteca::measure_footprint(make_h3_config(20, k_rank, has_cfg, host_history), m_va).vram_bytes();
}

std::size_t liteca_host_bytes(int m_va, int k_rank, bool has_cfg) noexcept {
  return liteca::measure_footprint(make_h3_config(20, k_rank, has_cfg, true), m_va).host_bytes();
}

void liteca_gate_add_accum(const LiteCaPass& pass, int module_idx, const nn::Gate& gate, const __nv_bfloat16* y,
                           cudaStream_t stream) {
  liteca::Cache* c = pass.cache;
  if (!c) return;
  gate_add_accum_f32(gate.h.data, y, gate.scale, gate.stride, gate.ranges, gate.count, gate.row_mod, gate.h.rows,
                     c->module_weights_dev(module_idx), c->accum_dev(), pass.va_begin, c->m_tokens(),
                     c->modality_layout(), hidden, c->config().schedule.k_rank, stream);
}

void LiteCaSession::init(Model& model, const Request& request, bool has_cfg, bool host_history, cudaStream_t stream) {
  const int steps = int(request.sigmas.size()) - 1;
  TELA_CHECK(steps >= liteca::k_min_steps, "liteca: requires at least 10 denoising steps");
  const VaSlice va = inspect_va_slice(request.layout);
  if (has_cfg) {
    const VaSlice va_u = inspect_va_slice(request.layout_uncond);
    TELA_CHECK(va_u.a_rows == va.a_rows && va_u.v_rows == va.v_rows,
               "liteca: cond and uncond VA token counts must match");
  }

  a_rows_ = va.a_rows;
  v_rows_ = va.v_rows;
  ttc_enabled_ = true;
  ttc_off_logged_ = false;

  if (!model.liteca_cache) model.liteca_cache = std::make_unique<liteca::Cache>();
  cache_ = model.liteca_cache.get();

  const liteca::Config cfg = make_h3_config(steps, 0, has_cfg, host_history);
  liteca::Basis basis = build_h3_basis(model, request, cfg.schedule.k_rank, a_rows_ > 0, stream);
  cache_->init(cfg, a_rows_ + v_rows_, make_h3_modality_layout(a_rows_, v_rows_), basis.live_rank,
               std::move(basis.alpha), basis.weights_bf16, std::move(basis.active_modules), model.heap.device(),
               stream);
}

LiteCaPass LiteCaSession::pass_for(int branch, int step, const layout::Layout& layout) {
  TELA_CHECK(cache_ && cache_->active() && branch >= 0 && branch < cache_->config().branches,
             "liteca::pass_for: invalid branch");
  const VaSlice va = inspect_va_slice(layout);
  TELA_CHECK(va.a_rows == a_rows_ && va.v_rows == v_rows_, "liteca::pass_for: dynamic VA row count unsupported");
  return LiteCaPass{cache_, this, branch, step, va.va_begin, cache_->is_skip_step(branch, step)};
}

void LiteCaSession::finish_anchor(const LiteCaPass& pass, const Model& model, const Request& request, int eval_idx,
                                  const StepView& view, const Modulation& mod, const __nv_bfloat16* h,
                                  cudaStream_t stream) {
  if (!cache_) return;
  const __nv_bfloat16* h_out_va = pass.va_slice(h);
  if (ttc_enabled_ && pass.step >= cache_->config().schedule.warmup) {
    const Weights& w = model.weights;
    const Buffers& b = model.buffers;
    if (!w.head_norm || !w.io.head_adaln || !w.head.has_output_head()) {
      ttc_enabled_ = false;
      if (!ttc_off_logged_) {
        ttc_off_logged_ = true;
        perf::state().note("liteca_ttc_off", "missing_head_weights");
      }
    } else {
      const float* curve = b.curve + std::size_t(eval_idx) * b.timesteps * w.curve_dim;
      norm::project_adaln(curve, int(mod.timesteps.size()), w.io.head_adaln, w.io.head_adaln_bias, 2 * hidden,
                          b.head_adaln, stream, w.curve_dim);
      std::array<liteca::HeadSpec, 2> heads{};
      int n_heads = 0;
      if (v_rows_ > 0 && !detail::is_video_locked(request)) {
        const float* v_scale = b.head_adaln + std::size_t(mod.video_t) * 2 * hidden + hidden;
        const StepInterval v_iv{view.sigmas.video, view.sigmas.next_video, request.shift_video, request.shift_video};
        const HeadView vh = select_head(w.head, false, v_iv, b.head_scratch, stream);
        heads[std::size_t(n_heads++)] = {liteca::HeadNorm::rms, w.head_norm, v_scale, eps, vh.weight, video_in,
                                         a_rows_, v_rows_};
      }
      if (a_rows_ > 0 && w.has_audio && !detail::is_audio_forced(request)) {
        const float* a_scale = b.head_adaln + std::size_t(mod.audio_t) * 2 * hidden + hidden;
        const float audio_shift_to = request.audio_scale == 1.f ? request.shift_video : request.shift_audio;
        const StepInterval a_iv{view.sigmas.audio, view.sigmas.next_audio, request.shift_video, audio_shift_to};
        const HeadView ah = select_head(w.head, true, a_iv, b.head_scratch, stream);
        heads[std::size_t(n_heads++)] = {liteca::HeadNorm::rms, w.head_norm, a_scale, eps, ah.weight, audio_in, 0,
                                         a_rows_};
      }
      (void)cache_->update_ttc(pass.branch, pass.step, h_out_va,
                               std::span<const liteca::HeadSpec>(heads.data(), std::size_t(n_heads)), stream);
    }
  }
  cache_->commit_anchor(pass.branch, pass.step, h_out_va, stream);
}

}
