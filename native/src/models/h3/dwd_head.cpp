#include "models/h3/dwd_head.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "models/common/quantize.h"
#include "models/h3/kernels/dwd_kernels.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

using namespace dwd;

struct ShiftSchedule {
  int shift_s = 0;
  int shift_t = 0;
  struct BlockStep {
    std::vector<int> q_idx;
    std::vector<int> k_idx;
    std::vector<int> tile_win;
    std::vector<int> tile_q0;
    std::vector<int> blocks_done;
    std::vector<WindowSpec> descs;
  };
  std::vector<BlockStep> steps;
};

struct DwdGeometry {
  int t = 0;
  int h = 0;
  int w = 0;
  int nb = 0;
  int slot_rows = 0;
  int total_rows = 0;
  std::vector<int> row_start;
  std::array<ShiftSchedule, 2> shifts;
};

std::vector<std::pair<int, int>> axis_spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = (n + shift + size - 1) / size;
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0);
    const int hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) out.emplace_back(lo, hi);
  }
  return out;
}

DwdGeometry build_geometry(int t_dim, int h_dim, int w_dim) {
  DwdGeometry g;
  g.t = t_dim;
  g.h = h_dim;
  g.w = w_dim;
  const int hw = h_dim * w_dim;
  g.nb = (t_dim + k_block_t - 1) / k_block_t;
  g.slot_rows = k_block_t * hw + k_global;
  g.row_start.resize(g.nb + 1);
  for (int b = 0; b <= g.nb; ++b) g.row_start[b] = std::min(b * k_block_t, t_dim) * hw + b * k_global;
  g.total_rows = g.row_start[g.nb];

  auto slot_of = [&](int t, int y, int x) {
    const int b = t / k_block_t;
    return (b % k_ring) * g.slot_rows + (t - b * k_block_t) * hw + y * w_dim + x;
  };
  auto gslot_of = [&](int b, int s) {
    return (b % k_ring) * g.slot_rows + (g.row_start[b + 1] - g.row_start[b] - k_global) + s;
  };

  constexpr std::array<std::pair<int, int>, 2> k_shift_cfg = {{{0, 0}, {k_window / 2, k_time_shift}}};
  for (int si = 0; si < 2; ++si) {
    ShiftSchedule& sched = g.shifts[si];
    sched.shift_s = k_shift_cfg[si].first;
    sched.shift_t = k_shift_cfg[si].second;
    sched.steps.resize(g.nb);
    std::vector<int> done_at(g.nb, 0);

    for (auto [t_lo, t_hi] : axis_spans(t_dim, sched.shift_t, k_block_t)) {
      const int b0 = t_lo / k_block_t;
      const int b1 = (t_hi - 1) / k_block_t;
      auto& step = sched.steps[b1];

      std::vector<int> gk;
      gk.reserve(std::size_t(b1 - b0 + 1) * k_global);
      for (int b = b0; b <= b1; ++b)
        for (int s = 0; s < k_global; ++s) gk.push_back(gslot_of(b, s));

      for (auto [y_lo, y_hi] : axis_spans(h_dim, sched.shift_s, k_window)) {
        for (auto [x_lo, x_hi] : axis_spans(w_dim, sched.shift_s, k_window)) {
          const int q_off = int(step.q_idx.size());
          const int k_off = int(step.k_idx.size());
          for (int t = t_lo; t < t_hi; ++t)
            for (int y = y_lo; y < y_hi; ++y)
              for (int x = x_lo; x < x_hi; ++x) {
                const int sl = slot_of(t, y, x);
                step.q_idx.push_back(sl);
                step.k_idx.push_back(sl);
              }
          const int q_len = int(step.q_idx.size()) - q_off;
          step.k_idx.insert(step.k_idx.end(), gk.begin(), gk.end());
          const int win_id = int(step.descs.size());
          step.descs.push_back({q_off, q_len, k_off, int(step.k_idx.size()) - k_off});
          for (int q0 = 0; q0 < q_len; q0 += 64) {
            step.tile_win.push_back(win_id);
            step.tile_q0.push_back(q0);
          }
        }
      }
      for (int b = b0; b <= b1; ++b) done_at[b] = std::max(done_at[b], b1);
    }

    for (int b = 0; b < g.nb; ++b) {
      auto& step = sched.steps[b];
      const int len_b = g.row_start[b + 1] - g.row_start[b];
      const int s0 = (b % k_ring) * g.slot_rows;
      const int q_off = int(step.q_idx.size());
      const int k_off = int(step.k_idx.size());
      for (int s = 0; s < k_global; ++s) step.q_idx.push_back(gslot_of(b, s));
      for (int r = 0; r < len_b; ++r) step.k_idx.push_back(s0 + r);
      const int win_id = int(step.descs.size());
      step.descs.push_back({q_off, k_global, k_off, len_b});
      for (int q0 = 0; q0 < k_global; q0 += 64) {
        step.tile_win.push_back(win_id);
        step.tile_q0.push_back(q0);
      }
      for (int c = 0; c < g.nb; ++c)
        if (done_at[c] == b) step.blocks_done.push_back(c);
    }
  }
  return g;
}

bool is_int8_linear(const Safetensors& st, const std::string& prefix) {
  if (!quant::has_comfy_quant(st, prefix)) return false;
  const TensorView& w = st.at(prefix + ".weight");
  if (w.dtype != Dtype::i8) return false;
  const int cols = (w.shape.size() >= 2) ? static_cast<int>(w.shape[1]) : 0;
  quant::verify_convrot_256(st, prefix, cols);
  return true;
}

int validate_dwd_header(const Safetensors& st, const std::filesystem::path& path) {
  if (!st.has("dwd_norm_out.linear.weight") || !st.has("dwd_pixel_refiner.register_tokens"))
    throw std::runtime_error("dwd_head: missing SolH3DWDHead tensors in " + path.string());
  int num_layers = 0;
  while (num_layers < 64 && st.has("dwd_pixel_refiner.blocks." + std::to_string(num_layers) + ".norm1.weight"))
    ++num_layers;
  if (num_layers == 0) throw std::runtime_error("dwd_head: no dwd_pixel_refiner.blocks.* found in " + path.string());
  return num_layers;
}

template <class T>
void copy_to_device(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

}

struct SolH3DWDHead::Impl {
  struct Block {
    nn::RmsNorm<__nv_bfloat16, float> norm1{};
    nn::RmsNorm<__nv_bfloat16, float> norm2{};
    nn::Linear qkv{};
    nn::Linear out{};
    nn::Mlp ff{};
    const float* scale1 = nullptr;
    const float* scale2 = nullptr;
  };

  Arena weights_arena;
  const float* dwd_norm_w = nullptr;
  const float* dwd_norm_b = nullptr;
  const __nv_bfloat16* reg_tokens = nullptr;
  nn::Linear feature_expand{};
  nn::Linear first_proj_out{};
  nn::Linear proj_out{};
  nn::LayerNorm<__nv_bfloat16, float> norm_out{};
  std::vector<Block> blocks;
  bool any_int8 = false;

  void place_weights(Bump& alloc, const Safetensors& st, int num_layers, cudaStream_t stream) {
    const bool dry = (alloc.base == nullptr);
    auto upload_float = [&]<class T>(const std::string& key, std::initializer_list<std::int64_t> shape) -> T* {
      std::size_t elems = 1;
      for (std::int64_t d : shape) elems *= std::size_t(d);
      T* dev = alloc.alloc<T>(elems, 256);
      if (dry) return dev;
      expect_float(st, key, shape);
      const std::vector<T> host = read_as<T>(st, key);
      CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), elems * sizeof(T), cudaMemcpyHostToDevice, stream));
      return dev;
    };
    auto upload_f32 = [&](const std::string& key, std::initializer_list<std::int64_t> shape) {
      return upload_float.template operator()<float>(key, shape);
    };
    auto upload_bf16 = [&](const std::string& key, std::initializer_list<std::int64_t> shape) {
      return upload_float.template operator()<__nv_bfloat16>(key, shape);
    };
    auto upload_linear = [&](const std::string& prefix, int rows, int cols) -> nn::Linear {
      linear::Weight w{};
      w.rows = rows;
      w.cols = cols;
      linear::Format fmt = linear::Format::bf16;
      if (is_int8_linear(st, prefix)) {
        fmt = linear::Format::int8;
        any_int8 = true;
        const std::size_t elems = std::size_t(rows) * cols;
        auto* codes = alloc.alloc<std::int8_t>(elems, 256);
        if (!dry) {
          const TensorView& wt = expect_tensor(st, prefix + ".weight", Dtype::i8, {rows, cols});
          CUDA_CHECK(cudaMemcpyAsync(codes, wt.data, elems, cudaMemcpyHostToDevice, stream));
        }
        const std::string sc_key = prefix + ".weight_scale";
        float* scale = (st.at(sc_key).shape.size() == 2) ? upload_f32(sc_key, {rows, 1}) : upload_f32(sc_key, {rows});
        w.codes = codes;
        w.scale = scale;
      } else {
        w.codes = upload_bf16(prefix + ".weight", {rows, cols});
      }
      if (st.has(prefix + ".bias")) w.bias = upload_bf16(prefix + ".bias", {rows});
      return {.w = w, .format = fmt};
    };

    dwd_norm_w = upload_f32("dwd_norm_out.linear.weight", {2 * k_dit_hidden, k_t_dim});
    dwd_norm_b = upload_f32("dwd_norm_out.linear.bias", {2 * k_dit_hidden});
    const std::string reg_key = "dwd_pixel_refiner.register_tokens";
    reg_tokens = (st.at(reg_key).shape.size() == 3) ? upload_bf16(reg_key, {1, k_reg_tokens, k_dim})
                                                    : upload_bf16(reg_key, {k_reg_tokens, k_dim});
    feature_expand = upload_linear("dwd_pixel_refiner.feature_expand", k_expand_dim, k_dit_hidden);
    first_proj_out = upload_linear("dwd_pixel_refiner.first_frame_proj_out", k_first_proj_dim, k_dim);
    proj_out = upload_linear("dwd_pixel_refiner.proj_out", k_proj_dim, k_dim);
    norm_out = {
        .weight = upload_f32("dwd_pixel_refiner.norm_out.weight", {k_dim}),
        .bias = upload_f32("dwd_pixel_refiner.norm_out.bias", {k_dim}),
        .eps = k_dec_eps,
    };

    for (int i = 0; i < num_layers; ++i) {
      const std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
      auto& blk = blocks[i];
      blk.norm1 = {.weight = upload_f32(p + "norm1.weight", {k_dim}), .eps = k_dec_eps};
      blk.norm2 = {.weight = upload_f32(p + "norm2.weight", {k_dim}), .eps = k_dec_eps};
      blk.scale1 = upload_f32(p + "scale1", {k_dim});
      blk.scale2 = upload_f32(p + "scale2", {k_dim});
      blk.qkv = upload_linear(p + "attn.to_qkv", k_qkv_dim, k_dim);
      blk.out = upload_linear(p + "attn.to_out", k_dim, k_dim);
      blk.ff = {
          .fc1 = upload_linear(p + "ff.w1", k_ff_w1, k_dim),
          .fc2 = upload_linear(p + "ff.w2", k_dim, k_ff_dim),
          .act = nn::Activation::swiglu,
      };
    }
  }

  void run_expand(nn::Ctx& c, const DwdGeometry& geo, nn::Tensor<__nv_bfloat16> x,
                  nn::Tensor<const __nv_bfloat16> video_h, const float* t_emb, int ph, int pw) const {
    auto phase = c.scope();
    auto scale_shift = c.alloc<float>(2, k_dit_hidden);
    if (!c.is_measuring())
      dwd::project_norm_params(t_emb, dwd_norm_w, dwd_norm_b, scale_shift.data, c.stream);

    const auto norm = nn::AdaNorm::layer(nullptr, k_dit_norm_eps, scale_shift.slice(1, 1).data,
                                         scale_shift.slice(0, 1).data);
    for (int b = 0; b < geo.nb; ++b) {
      auto s = c.scope();
      const int t0 = b * k_block_t;
      const int n_b = std::min(k_block_t, geo.t - t0);
      const int r0 = geo.row_start[b], r1 = geo.row_start[b + 1];
      auto normed = norm(c, video_h.slice(t0 * ph * pw, n_b * ph * pw));
      auto expanded = feature_expand(c, normed);
      if (!c.is_measuring()) {
        dwd::expand_permute(expanded.data, n_b, ph, pw, x.row(r0), c.stream);
        __nv_bfloat16* g_dst = x.row(r1 - k_global);
        CUDA_CHECK(cudaMemcpyAsync(g_dst, reg_tokens,
                                   std::size_t(k_reg_tokens) * k_dim * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, c.stream));
        CUDA_CHECK(cudaMemsetAsync(g_dst + std::size_t(k_reg_tokens) * k_dim, 0,
                                   std::size_t(k_dim) * sizeof(__nv_bfloat16), c.stream));
      }
    }
  }

  void run_blocks(nn::Ctx& c, const DwdGeometry& geo, nn::Tensor<__nv_bfloat16> x) const {
    auto phase = c.scope();
    const int hw = geo.h * geo.w;
    const int ring_rows = k_ring * geo.slot_rows;
    auto q_ring = c.alloc<__nv_bfloat16>(ring_rows, k_dim);
    auto key_ring = c.alloc<__nv_bfloat16>(ring_rows, k_dim);
    auto v_ring = c.alloc<__nv_bfloat16>(ring_rows, k_dim);
    auto out_ring = c.alloc<__nv_bfloat16>(ring_rows, k_dim);

    struct StepViews {
      const int* q_idx = nullptr;
      const int* k_idx = nullptr;
      const WindowSpec* descs = nullptr;
      const int* tile_win = nullptr;
      const int* tile_q0 = nullptr;
      int tiles = 0;
    };
    std::array<std::vector<StepViews>, 2> gpu_shifts;
    for (int si = 0; si < 2; ++si) {
      const auto& sched = geo.shifts[si];
      gpu_shifts[si].resize(geo.nb);
      std::vector<int> h_q, h_k, h_tw, h_tq;
      std::vector<WindowSpec> h_d;
      std::vector<std::array<std::size_t, 5>> offs(geo.nb);
      for (int b = 0; b < geo.nb; ++b) {
        const auto& st = sched.steps[b];
        offs[b] = {h_q.size(), h_k.size(), h_d.size(), h_tw.size(), h_tq.size()};
        h_q.insert(h_q.end(), st.q_idx.begin(), st.q_idx.end());
        h_k.insert(h_k.end(), st.k_idx.begin(), st.k_idx.end());
        h_d.insert(h_d.end(), st.descs.begin(), st.descs.end());
        h_tw.insert(h_tw.end(), st.tile_win.begin(), st.tile_win.end());
        h_tq.insert(h_tq.end(), st.tile_q0.begin(), st.tile_q0.end());
      }
      auto d_q = c.alloc<int>(int(h_q.size()), 1);
      auto d_k = c.alloc<int>(int(h_k.size()), 1);
      auto d_d = c.alloc<WindowSpec>(int(h_d.size()), 1);
      auto d_tw = c.alloc<int>(int(h_tw.size()), 1);
      auto d_tq = c.alloc<int>(int(h_tq.size()), 1);
      if (!c.is_measuring()) {
        copy_to_device(d_q.data, h_q, c.stream);
        copy_to_device(d_k.data, h_k, c.stream);
        copy_to_device(d_d.data, h_d, c.stream);
        copy_to_device(d_tw.data, h_tw, c.stream);
        copy_to_device(d_tq.data, h_tq, c.stream);
      }
      for (int b = 0; b < geo.nb; ++b) {
        const auto& st = sched.steps[b];
        gpu_shifts[si][b] = {d_q.data + offs[b][0], d_k.data + offs[b][1], d_d.data + offs[b][2],
                             d_tw.data + offs[b][3], d_tq.data + offs[b][4], int(st.tile_win.size())};
      }
    }

    for (int li = 0; li < int(blocks.size()); ++li) {
      const auto& blk = blocks[li];
      const auto& sched = geo.shifts[li & 1];
      for (int b = 0; b < geo.nb; ++b) {
        const int r0 = geo.row_start[b];
        const int len_b = geo.row_start[b + 1] - r0;
        const int n_b = (len_b - k_global) / hw;
        const int s0 = (b % k_ring) * geo.slot_rows;

        {
          auto s = c.scope();
          auto x_norm = blk.norm1(c, x.slice(r0, len_b));
          auto qkv = blk.qkv(c, x_norm);
          auto rope = c.alloc<float2>(len_b, k_rope_pairs);
          if (!c.is_measuring()) {
            dwd::build_block_rope(b * k_block_t, n_b, geo.h, geo.w, sched.shift_s, sched.shift_t,
                                  rope.data, c.stream);
            dwd::split_rms_rope_qkv(qkv.data, rope.data, len_b, q_ring.row(s0), key_ring.row(s0),
                                    v_ring.row(s0), c.stream);
          }
        }

        const auto& step = sched.steps[b];
        const auto& view = gpu_shifts[li & 1][b];
        if (view.tiles > 0 && !c.is_measuring()) {
          dwd::indexed_attend(q_ring.data, key_ring.data, v_ring.data, view.q_idx, view.k_idx, view.descs,
                              view.tile_win, view.tile_q0, view.tiles, out_ring.data, c.stream);
        }

        for (int c_blk : step.blocks_done) {
          auto s = c.scope();
          const int c0 = geo.row_start[c_blk];
          const int len_c = geo.row_start[c_blk + 1] - c0;
          const int cs = (c_blk % k_ring) * geo.slot_rows;
          auto xc = x.slice(c0, len_c);
          blk.out.add_to(c, out_ring.slice(cs, len_c), nn::Gate::make(xc, blk.scale1));
          auto x_norm = blk.norm2(c, xc);
          auto y_mlp = blk.ff(c, x_norm);
          nn::add_gated(c, nn::Gate::make(xc, blk.scale2), y_mlp);
        }
      }
    }
  }

  void project_rgb(nn::Ctx& c, const DwdGeometry& geo, nn::Tensor<const __nv_bfloat16> x,
                   DwdOutput* out) const {
    auto phase = c.scope();
    const int hw = geo.h * geo.w;
    const int out_h = geo.h * k_patch, out_w = geo.w * k_patch;
    const std::size_t frame_bytes = std::size_t(out_h) * out_w * 3;
    const int max_block_frames = k_first_t + (k_block_t - 1) * k_patch_t;
    auto d_rgb_ws = c.alloc_ws(std::size_t(max_block_frames) * frame_bytes);
    auto* d_rgb = static_cast<std::uint8_t*>(d_rgb_ws.data);

    int f_cursor = 0;
    for (int b = 0; b < geo.nb; ++b) {
      auto s = c.scope();
      const int r0 = geo.row_start[b];
      const int tok_rows = geo.row_start[b + 1] - r0 - k_global;
      const int n_b = tok_rows / hw;
      auto x_norm = norm_out(c, x.slice(r0, tok_rows));

      {
        auto ps = c.scope();
        auto proj = first_proj_out(c, x_norm.slice(0, hw));
        if (!c.is_measuring()) dwd::unpatchify_rgb(proj.data, 1, geo.h, geo.w, k_first_t, d_rgb, c.stream);
      }

      int block_frames = k_first_t;
      if (n_b > 1) {
        auto ps = c.scope();
        const int rem_f = (n_b - 1) * k_patch_t;
        auto proj = proj_out(c, x_norm.slice(hw, (n_b - 1) * hw));
        if (!c.is_measuring())
          dwd::unpatchify_rgb(proj.data, n_b - 1, geo.h, geo.w, k_patch_t, d_rgb + frame_bytes, c.stream);
        block_frames += rem_f;
      }

      if (!c.is_measuring()) {
        CUDA_CHECK(cudaMemcpyAsync(out->frames.data() + std::size_t(f_cursor) * frame_bytes, d_rgb,
                                   std::size_t(block_frames) * frame_bytes, cudaMemcpyDeviceToHost, c.stream));
      }
      f_cursor += block_frames;
    }
  }

  void run_decode(nn::Ctx& c, const DwdGeometry& geo, nn::Tensor<const __nv_bfloat16> video_h,
                  const float* t_emb, int ph, int pw, DwdOutput* out) const {
    auto x = c.alloc<__nv_bfloat16>(geo.total_rows, k_dim);
    run_expand(c, geo, x, video_h, t_emb, ph, pw);
    run_blocks(c, geo, x);
    project_rgb(c, geo, x, out);
  }
};

SolH3DWDHead::SolH3DWDHead(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SolH3DWDHead::~SolH3DWDHead() = default;

int SolH3DWDHead::output_frames(int video_t) {
  if (video_t <= 0) return 0;
  int frames = 0;
  for (int rem = video_t; rem > 0; rem -= k_block_t) {
    const int n = std::min(k_block_t, rem);
    frames += k_first_t + (n - 1) * k_patch_t;
  }
  return frames;
}

int SolH3DWDHead::validate(const std::filesystem::path& path) {
  const Safetensors st(path);
  return validate_dwd_header(st, path);
}

std::size_t SolH3DWDHead::working_set_bytes(const std::filesystem::path& path, int video_t, int video_h_lat,
                                            int video_w_lat) {
  const Safetensors st(path);
  const int num_layers = validate_dwd_header(st, path);
  Impl dry;
  dry.blocks.resize(num_layers);
  Bump m = Bump::measure();
  dry.place_weights(m, st, num_layers, nullptr);
  std::size_t total = m.bytes();
  if (video_t > 0 && video_h_lat > 0 && video_w_lat > 0 && (video_h_lat % 2) == 0 && (video_w_lat % 2) == 0) {
    const int ph = video_h_lat / 2, pw = video_w_lat / 2;
    const DwdGeometry geo = build_geometry(video_t, video_h_lat, video_w_lat);
    const nn::Tensor<const __nv_bfloat16> video_view{nullptr, video_t * ph * pw, k_dit_hidden};
    nn::Ctx measure_ctx = nn::Ctx::measure();
    dry.run_decode(measure_ctx, geo, video_view, nullptr, ph, pw, nullptr);
    total += measure_ctx.total_bytes();
  }
  return total;
}

std::unique_ptr<SolH3DWDHead> SolH3DWDHead::load(const std::filesystem::path& path, cudaStream_t stream) {
  Safetensors st(path);
  const int num_layers = validate_dwd_header(st, path);

  auto impl = std::make_unique<Impl>();
  impl->blocks.resize(num_layers);
  Bump m = Bump::measure();
  impl->place_weights(m, st, num_layers, stream);
  impl->weights_arena.resize(m.bytes());
  Bump a = Bump::over(impl->weights_arena.at(0), impl->weights_arena.capacity());
  impl->place_weights(a, st, num_layers, stream);
  gpu::sync_setup(stream);
  log("dwd_head", std::format("loaded SolH3DWDHead layers={} format={} weights_mib={:.1f}",
                              num_layers, impl->any_int8 ? "int8_convrot" : "bf16",
                              double(impl->weights_arena.capacity()) / (1024.0 * 1024.0)));
  return std::unique_ptr<SolH3DWDHead>(new SolH3DWDHead(std::move(impl)));
}

DwdOutput SolH3DWDHead::decode(const __nv_bfloat16* video_h, const float* t_emb, int video_t, int video_h_lat,
                               int video_w_lat, Arena& scratch, cudaStream_t stream) const {
  if (video_t <= 0 || video_h_lat <= 0 || video_w_lat <= 0 || (video_h_lat % 2) || (video_w_lat % 2))
    throw std::runtime_error("dwd_head: video latent dimensions must be positive with even H, W");
  const int ph = video_h_lat / 2, pw = video_w_lat / 2;
  const DwdGeometry geo = build_geometry(video_t, video_h_lat, video_w_lat);
  const nn::Tensor<const __nv_bfloat16> video_view{video_h, video_t * ph * pw, k_dit_hidden};

  nn::Ctx measure_ctx = nn::Ctx::measure();
  impl_->run_decode(measure_ctx, geo, video_view, t_emb, ph, pw, nullptr);
  if (scratch.capacity() < measure_ctx.total_bytes()) scratch.resize(measure_ctx.total_bytes());

  const int out_h = geo.h * k_patch, out_w = geo.w * k_patch;
  const int total_frames = output_frames(geo.t);
  DwdOutput out;
  out.frame_count = total_frames;
  out.width = out_w;
  out.height = out_h;
  out.frames.resize(std::size_t(total_frames) * out_h * out_w * 3);

  nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  impl_->run_decode(ctx, geo, video_view, t_emb, ph, pw, &out);
  gpu::sync_download(stream);
  return out;
}

}
