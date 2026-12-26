#include "common/bf16_support.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/flash_vae.h"
#include "models/relayvsr/options.h"
#include "models/relayvsr/pipeline.h"
#include "models/relayvsr/schedule.h"

#include <nlohmann/json.hpp>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::models::relayvsr;

void build_mini_dit(const fs::path& path, int upscale, int depth = 2) {
  constexpr int D = 256;
  constexpr int FFN = 256;
  std::mt19937 rng(303);
  std::uniform_real_distribution<float> dist(-0.06f, 0.06f);

  std::vector<std::vector<__nv_bfloat16>> bufs;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float fixed = 999.0f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<__nv_bfloat16> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(fixed != 999.0f ? fixed : dist(rng));
    bufs.push_back(std::move(v));
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::bf16, std::move(shape),
                                    reinterpret_cast<const std::byte*>(bufs.back().data()), n * 2});
  };
  auto add_lin = [&](const std::string& stem, int r, int c) {
    add_bf16(stem + ".weight", {r, c});
    add_bf16(stem + ".bias", {r}, 0.0f);
  };

  add_bf16("positive_conditioning", {8, 64});
  const int lq_c_in = 3 * (4 * upscale) * (4 * upscale);
  add_bf16("lq_proj_in.conv1.weight", {32, lq_c_in, 1, 1});
  add_bf16("lq_proj_in.conv1.bias", {32}, 0.0f);
  add_bf16("lq_proj_in.norm1.weight", {32}, 1.0f);
  add_bf16("lq_proj_in.conv2.weight", {D, 32, 3, 3});
  add_bf16("lq_proj_in.conv2.bias", {D}, 0.0f);
  add_bf16("lq_proj_in.norm2.weight", {D}, 1.0f);
  add_lin("lq_proj_in.linear", D, D);
  add_bf16("patch_embedding.weight", {D, 48, 1, 2, 2});
  add_bf16("patch_embedding.bias", {D}, 0.0f);
  add_lin("text_embedding.0", D, 64);
  add_lin("text_embedding.2", D, D);
  add_lin("time_embedding.0", D, 64);
  add_lin("time_embedding.2", D, D);
  add_lin("time_projection.1", 6 * D, D);
  add_bf16("head.modulation", {1, 2, D}, 0.0f);
  add_lin("head.head", 192, D);

  for (int i = 0; i < depth; ++i) {
    const std::string bp = "blocks." + std::to_string(i) + ".";
    add_bf16(bp + "modulation", {1, 6, D}, 0.0f);
    add_bf16(bp + "self_attn.norm_q.weight", {D}, 1.0f);
    add_bf16(bp + "self_attn.norm_k.weight", {D}, 1.0f);
    add_bf16(bp + "cross_attn.norm_q.weight", {D}, 1.0f);
    add_bf16(bp + "cross_attn.norm_k.weight", {D}, 1.0f);
    add_bf16(bp + "norm3.weight", {D}, 1.0f);
    add_bf16(bp + "norm3.bias", {D}, 0.0f);
    for (const char* s : {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
                          "cross_attn.v", "cross_attn.o"}) {
      add_lin(bp + s, D, D);
    }
    add_lin(bp + "ffn.0", FFN, D);
    add_lin(bp + "ffn.2", D, FFN);
  }
  write_safetensors(path, entries);
}

void build_mini_flash_vae(const fs::path& path, int upscale) {
  constexpr int D = 512;
  constexpr int KV = 128;
  constexpr int HID = 128;
  constexpr int DEPTH = 2;
  std::mt19937 rng(404);
  std::uniform_real_distribution<float> dist(-0.06f, 0.06f);
  std::vector<std::vector<float>> bufs;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, float fixed = 999.0f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = (fixed != 999.0f) ? fixed : dist(rng);
    bufs.push_back(std::move(v));
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape),
                                    reinterpret_cast<const std::byte*>(bufs.back().data()), n * sizeof(float)});
  };
  add_f32("lr_encoder.layers.0.weight", {64, 3, 3, 3});
  add_f32("lr_encoder.layers.0.bias", {64}, 0.0f);
  add_f32("lr_encoder.layers.2.weight", {128, 64, 3, 3});
  add_f32("lr_encoder.layers.2.bias", {128}, 0.0f);
  add_f32("lr_encoder.layers.4.weight", {128, 128, 3, 3});
  add_f32("lr_encoder.layers.4.bias", {128}, 0.0f);
  add_f32("lr_encoder.layers.6.weight", {D, 128, 1, 1});
  add_f32("lr_encoder.layers.6.bias", {D}, 0.0f);
  add_f32("lr_encoder.norm.weight", {D}, 1.0f);
  add_f32("condition_encoder.projection.weight", {D, 48, 1, 1});
  add_f32("condition_encoder.projection.bias", {D}, 0.0f);
  add_f32("condition_encoder.norm.weight", {D}, 1.0f);
  add_f32("video_type_embedding", {1, 1, D}, 0.01f);
  add_f32("condition_type_embedding", {1, 1, D}, -0.01f);
  add_f32("spatial_head.0.weight", {256, D});
  add_f32("spatial_head.0.bias", {256}, 0.0f);
  add_f32("residual_projection.weight", {768, 256});
  add_f32("residual_projection.bias", {768}, 0.0f);
  add_f32("condition_rgb_projection.weight", {768, 256});
  add_f32("condition_rgb_projection.bias", {768}, 0.0f);
  for (int i = 0; i < DEPTH; ++i) {
    const std::string bp = "backbone.blocks." + std::to_string(i) + ".";
    add_f32(bp + "attention_norm.weight", {D}, 1.0f);
    add_f32(bp + "feed_forward_norm.weight", {D}, 1.0f);
    add_f32(bp + "attention.query.weight", {D, D});
    add_f32(bp + "attention.query.bias", {D}, 0.0f);
    add_f32(bp + "attention.key.weight", {KV, D});
    add_f32(bp + "attention.key.bias", {KV}, 0.0f);
    add_f32(bp + "attention.value.weight", {KV, D});
    add_f32(bp + "attention.value.bias", {KV}, 0.0f);
    add_f32(bp + "attention.condition_key.weight", {KV, D});
    add_f32(bp + "attention.condition_key.bias", {KV}, 0.0f);
    add_f32(bp + "attention.condition_value.weight", {KV, D});
    add_f32(bp + "attention.condition_value.bias", {KV}, 0.0f);
    add_f32(bp + "attention.key_norm.weight", {64}, 1.0f);
    add_f32(bp + "attention.value_norm.weight", {64}, 1.0f);
    add_f32(bp + "attention.output.weight", {D, D});
    add_f32(bp + "attention.output.bias", {D}, 0.0f);
    add_f32(bp + "feed_forward.gate_up_proj.weight", {2 * HID, D});
    add_f32(bp + "feed_forward.down.weight", {D, HID});
  }
  std::vector<std::pair<std::string, std::string>> meta = {
      {"config", R"({"upscale_factor":)" + std::to_string(upscale) +
                     R"(,"spatial_attention":{"video_window_size":[24,24],"condition_self_window_size":[48,48]}})"}};
  write_safetensors(path, entries, meta);
}

std::vector<std::uint8_t> make_lr_clip(int frames, int h, int w) {
  std::vector<std::uint8_t> lr(os::checked_rgb_bytes(frames, h, w));
  for (std::size_t i = 0; i < lr.size(); ++i) lr[i] = static_cast<std::uint8_t>((i * 41 + 17) & 0xFF);
  return lr;
}

class CaptureSink final : public engine::FrameSink {
 public:
  void open(int width, int height, int, double, const engine::VideoAudioSource&, int, int) override {
    width_ = width;
    height_ = height;
    frame_bytes_ = os::checked_rgb_bytes(1, height, width);
    frames_.clear();
    count_ = 0;
    finished_ = false;
  }
  void write_frame(const std::uint8_t* rgb24) override {
    if (throw_at_ >= 0 && count_ == throw_at_) throw std::runtime_error("injected_sink_failure");
    frames_.insert(frames_.end(), rgb24, rgb24 + frame_bytes_);
    ++count_;
  }
  void finish() override { finished_ = true; }

  int throw_at_ = -1;
  int width_ = 0;
  int height_ = 0;
  std::size_t frame_bytes_ = 0;
  int count_ = 0;
  bool finished_ = false;
  std::vector<std::uint8_t> frames_;
};

class Pass2TruncatingSource final : public engine::FrameSource {
 public:
  Pass2TruncatingSource(const std::uint8_t* data, int total_frames, int pass2_limit, int w, int h)
      : data_(data), total_(total_frames), pass2_limit_(pass2_limit), w_(w), h_(h),
        fbytes_(os::checked_rgb_bytes(1, h, w)) {}
  int width() const noexcept override { return w_; }
  int height() const noexcept override { return h_; }
  int frame_count() const noexcept override { return 0; }
  double fps() const noexcept override { return 24.0; }
  bool read_frame(std::uint8_t* dst) override {
    const int cap = pass_ == 0 ? total_ : pass2_limit_;
    if (cursor_ >= cap) return false;
    std::memcpy(dst, data_ + std::size_t(cursor_) * fbytes_, fbytes_);
    ++cursor_;
    return true;
  }
  void reset() override {
    ++pass_;
    cursor_ = 0;
  }

 private:
  const std::uint8_t* data_;
  int total_;
  int pass2_limit_;
  int w_;
  int h_;
  std::size_t fbytes_;
  int pass_ = 0;
  int cursor_ = 0;
};

void test_flash_vae_streaming_window_boundaries(const fs::path& vae_path, bool fast) {
  const Safetensors vae_st(vae_path);
  const FlashConfig fc = probe_flash_config(vae_st, 2);
  gpu::Stream st = gpu::Stream::create();
  RelayFlashVae vae;
  vae.load(vae_st, 2, st.get());

  constexpr int h_in = 32, w_in = 32;
  const int h_out = h_in * 2, w_out = w_in * 2;
  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, fc.latent_stride);
  const std::size_t in_fbytes = os::checked_rgb_bytes(1, h_in, w_in);
  const std::size_t out_fbytes = os::checked_rgb_bytes(1, h_out, w_out);

  const std::vector<int> lengths = fast ? std::vector<int>{17} : std::vector<int>{1, 15, 16, 17, 33};
  for (int t_in : lengths) {
    const std::vector<int> kfs = relay_keyframes(t_in, 8);
    std::vector<__nv_bfloat16> z0(kfs.size() * h_lat * w_lat * 48);
    for (std::size_t i = 0; i < z0.size(); ++i) z0[i] = __float2bfloat16_rn(0.04f * float(int(i % 23) - 11));
    const std::vector<std::uint8_t> lr = make_lr_clip(t_in, h_in, w_in);

    for (plan::CudaGraph gmode : {plan::CudaGraph::off, plan::CudaGraph::on}) {
      std::vector<std::uint8_t> mat_out(std::size_t(t_in) * out_fbytes);
      vae.decode(z0.data(), lr.data(), t_in, h_in, w_in, kfs, 1.0f, gmode, mat_out.data(), st.get());
      CUDA_CHECK(cudaStreamSynchronize(st.get()));

      std::vector<std::uint8_t> stream_out(std::size_t(t_in) * out_fbytes);
      struct ReadCtx {
        const std::vector<std::uint8_t>* lr;
        int t_in;
        std::size_t in_fbytes;
        int calls = 0;
      } rctx{&lr, t_in, in_fbytes, 0};
      struct WriteCtx {
        std::vector<std::uint8_t>* out;
        int t_in;
        std::size_t out_fbytes;
        int calls = 0;
      } wctx{&stream_out, t_in, out_fbytes, 0};
      auto read_cb = [](void* raw, std::uint8_t* dst) -> bool {
        auto* c = static_cast<ReadCtx*>(raw);
        if (c->calls >= c->t_in) return false;
        std::memcpy(dst, c->lr->data() + std::size_t(c->calls) * c->in_fbytes, c->in_fbytes);
        ++c->calls;
        return true;
      };
      auto write_cb = [](void* raw, const std::uint8_t* src) {
        auto* c = static_cast<WriteCtx*>(raw);
        require(c->calls < c->t_in, "write_fn overflow");
        std::memcpy(c->out->data() + std::size_t(c->calls) * c->out_fbytes, src, c->out_fbytes);
        ++c->calls;
      };
      vae.decode(z0.data(), +read_cb, &rctx, t_in, h_in, w_in, kfs, 1.0f, gmode, +write_cb, &wctx, st.get());
      CUDA_CHECK(cudaStreamSynchronize(st.get()));

      require(rctx.calls == t_in, "read_frame called strictly t_in times for t_in=" + std::to_string(t_in));
      require(wctx.calls == t_in, "write_frame called strictly t_in times for t_in=" + std::to_string(t_in));
      require(stream_out == mat_out, "0-byte diff vs materialized Flash VAE decode for t_in=" + std::to_string(t_in));
    }
  }
}

void test_flash_vae_odd_res_and_async_u8_parity(const fs::path& vae_path, bool fast) {
  const Safetensors vae_st(vae_path);
  const FlashConfig fc = probe_flash_config(vae_st, 2);
  gpu::Stream st = gpu::Stream::create();
  RelayFlashVae vae;
  vae.load(vae_st, 2, st.get());

  struct Case {
    int t_in, h_in, w_in;
  };
  const std::vector<Case> cases = fast ? std::vector<Case>{{9, 33, 35}}
                                       : std::vector<Case>{{1, 33, 35}, {9, 33, 35}, {17, 33, 35}, {25, 45, 51}};
  for (const Case& c : cases) {
    const int h_out = c.h_in * 2, w_out = c.w_in * 2;
    const auto [h_lat, w_lat] = relay_latent_size(c.h_in, c.w_in, fc.latent_stride);
    const std::size_t out_fbytes = os::checked_rgb_bytes(1, h_out, w_out);
    const std::vector<int> kfs = relay_keyframes(c.t_in, 8);
    std::vector<__nv_bfloat16> z0(kfs.size() * h_lat * w_lat * 48);
    for (std::size_t i = 0; i < z0.size(); ++i) z0[i] = __float2bfloat16_rn(0.05f * float(int(i % 29) - 14));
    const std::vector<std::uint8_t> lr = make_lr_clip(c.t_in, c.h_in, c.w_in);

    std::vector<std::uint8_t> ref_sync_u8(std::size_t(c.t_in) * out_fbytes);
    std::vector<float> ref_f32(std::size_t(c.t_in) * out_fbytes);
    vae.decode(z0.data(), lr.data(), c.t_in, c.h_in, c.w_in, kfs, 1.0f, plan::CudaGraph::off, ref_sync_u8.data(),
               st.get(), nullptr, nullptr, ref_f32.data());
    CUDA_CHECK(cudaStreamSynchronize(st.get()));

    for (plan::CudaGraph gmode : {plan::CudaGraph::off, plan::CudaGraph::on}) {
      std::vector<std::uint8_t> async_u8_out(std::size_t(c.t_in) * out_fbytes);
      vae.decode(z0.data(), lr.data(), c.t_in, c.h_in, c.w_in, kfs, 1.0f, gmode, async_u8_out.data(), st.get());
      CUDA_CHECK(cudaStreamSynchronize(st.get()));
      require(async_u8_out == ref_sync_u8,
              "RelayFlashVae async_u8 vs sync_u8 parity mismatch at t=" + std::to_string(c.t_in) + " " +
                  std::to_string(c.w_in) + "x" + std::to_string(c.h_in) +
                  " graph=" + std::to_string(int(gmode)));
    }
    for (float v : ref_f32) require(std::isfinite(v), "RelayFlashVae f32 output has non-finite value");
  }
}

void test_dit_streamed_vs_resident_parity(const fs::path& root) {
  constexpr int k_depth = 9;
  constexpr int k_frames = 3;
  constexpr int h_in = 32, w_in = 32;
  const fs::path dit9_path = root / "diffusion_models" / "relayvsr_x2_lightx2v_mini9.safetensors";
  build_mini_dit(dit9_path, 2, k_depth);
  auto st_owner = std::make_shared<Safetensors>(dit9_path);
  const std::optional<ArchConfig> arch_opt = probe_arch(*st_owner);
  require(arch_opt.has_value() && arch_opt->depth == k_depth, "probed depth=9 mini RelayDit");
  ArchConfig arch = *arch_opt;
  arch.upscale_factor = 2;

  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, arch.latent_stride);
  const std::vector<std::uint8_t> lr = make_lr_clip(k_frames, h_in, w_in);
  const std::size_t x1_elems = std::size_t(48) * k_frames * h_lat * w_lat;
  std::vector<float> x1_h(x1_elems);
  for (std::size_t i = 0; i < x1_elems; ++i) x1_h[i] = 0.03f * float(int(i % 19) - 9);

  gpu::Stream st = gpu::Stream::create();
  Arena io_arena;
  const std::size_t lr_bytes = round_up(lr.size(), std::size_t(256));
  const std::size_t x1_bytes = round_up(x1_elems * sizeof(float), std::size_t(256));
  const std::size_t z0_bytes = round_up(x1_elems * sizeof(__nv_bfloat16), std::size_t(256));
  const std::size_t v_bytes = round_up(x1_elems * sizeof(float), std::size_t(256));
  io_arena.resize(lr_bytes + x1_bytes + z0_bytes + v_bytes);
  auto* lr_dev = reinterpret_cast<std::uint8_t*>(io_arena.at(0));
  auto* x1_dev = reinterpret_cast<float*>(io_arena.at(0) + lr_bytes);
  auto* z0_dev = reinterpret_cast<__nv_bfloat16*>(io_arena.at(0) + lr_bytes + x1_bytes);
  auto* v_dev = reinterpret_cast<float*>(io_arena.at(0) + lr_bytes + x1_bytes + z0_bytes);
  CUDA_CHECK(cudaMemcpyAsync(lr_dev, lr.data(), lr.size(), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(x1_dev, x1_h.data(), x1_elems * sizeof(float), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  for (linear::Format fmt : {linear::Format::bf16, linear::Format::int8}) {
    RelayDit dit_res;
    dit_res.load(st_owner, arch, fmt, 0, {}, st.get());
    require(dit_res.resident_blocks() == k_depth, "resident RelayDit expected 0 streamed blocks");

    RelayDit dit_str;
    dit_str.load(st_owner, arch, fmt, std::size_t(1) << 20, {}, st.get());
    require(dit_str.resident_blocks() == 0,
            "streamed RelayDit expected 9 streamed blocks, got resident=" + std::to_string(dit_str.resident_blocks()));

    for (plan::CudaGraph gmode : {plan::CudaGraph::off, plan::CudaGraph::on}) {
      dit_res.forward(lr_dev, x1_dev, z0_dev, v_dev, k_frames, h_in, w_in, 500.0f, gmode, 0, st.get());
      CUDA_CHECK(cudaStreamSynchronize(st.get()));
      std::vector<float> v_res(x1_elems);
      CUDA_CHECK(cudaMemcpy(v_res.data(), v_dev, x1_elems * sizeof(float), cudaMemcpyDeviceToHost));

      dit_str.forward(lr_dev, x1_dev, z0_dev, v_dev, k_frames, h_in, w_in, 500.0f, gmode, std::size_t(1) << 20, st.get());
      CUDA_CHECK(cudaStreamSynchronize(st.get()));
      std::vector<float> v_str(x1_elems);
      CUDA_CHECK(cudaMemcpy(v_str.data(), v_dev, x1_elems * sizeof(float), cudaMemcpyDeviceToHost));

      double max_abs = 0.0;
      for (std::size_t i = 0; i < x1_elems; ++i) {
        require(std::isfinite(v_res[i]) && std::isfinite(v_str[i]), "RelayDit streamed/resident non-finite");
        max_abs = std::max(max_abs, std::fabs(double(v_res[i]) - double(v_str[i])));
      }
      require(max_abs == 0.0,
              "RelayDit streamed(9) vs resident(0) mismatch fmt=" + std::to_string(int(fmt)) +
                  " graph=" + std::to_string(int(gmode)) + " max_abs=" + std::to_string(max_abs));
    }
  }
}

void test_pipeline_streaming_end_to_end(const fs::path& root, const fs::path& dit_path) {
  engine::Options opts;
  opts.checkpoint = dit_path;
  opts.models = root;
  opts.has_explicit_models = true;
  opts.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:x2:interval=8:seed=42");
  opts.cuda_graph = plan::CudaGraph::off;

  const engine::Family fam = family();
  gpu::Stream st = gpu::Stream::create();
  std::unique_ptr<engine::Pipeline> pipe = fam.create();
  require(pipe != nullptr, "RelayVsrPipeline created");
  pipe->configure(opts, gpu::pick(gpu::read(0), {}), st.get(), nullptr, nullptr);
  const engine::ModelSpec spec = pipe->spec();
  require(spec.supports_streaming_source && spec.supports_streaming_sink, "RelayVsrPipeline reports streaming support");

  constexpr int t_in = 17, h_in = 32, w_in = 32;
  const std::vector<std::uint8_t> lr = make_lr_clip(t_in, h_in, w_in);

  const std::pair<int, int> targets[] = {{0, 0}, {48, 48}, {80, 44}};
  for (const auto& [tw, th] : targets) {
    tela_inputs in_mat{};
    in_mat.guide = lr.data();
    in_mat.guide_frames = t_in;
    in_mat.guide_width = w_in;
    in_mat.guide_height = h_in;
    in_mat.guide_fps = 24.0f;
    in_mat.width = tw;
    in_mat.height = th;
    in_mat.seed = 42;
    const engine::RenderResult mat_res = pipe->render(in_mat, st.get(), nullptr, nullptr);

    tela_inputs in_str{};
    in_str.width = tw;
    in_str.height = th;
    in_str.seed = 42;
    engine::MemoryFrameSource mem_src(lr.data(), t_in, w_in, h_in, 24.0);
    CaptureSink cap_sink;
    const engine::RenderResult str_res = pipe->render(in_str, {&mem_src, &cap_sink}, st.get(), nullptr, nullptr);

    require(str_res.streamed_output && cap_sink.finished_, "streaming render committed FrameSink");
    require(str_res.frame_count == t_in && cap_sink.count_ == t_in, "streaming frame count exact");
    require(str_res.width == mat_res.width && str_res.height == mat_res.height, "streaming output dims match");
    require(cap_sink.frames_ == mat_res.frames,
            "0-byte parity between streaming and materialized RelayVsrPipeline for target " + std::to_string(tw) + "x" +
                std::to_string(th));
  }

  if (engine::find_media_tool("ffmpeg").has_value() && engine::find_media_tool("ffprobe").has_value()) {
    const fs::path in_mp4 = root / "in_with_audio.mp4";
    const fs::path out_mp4 = root / "out_streamed.mp4";
    std::vector<float> pcm(std::size_t(48000) * 2);
    for (int i = 0; i < 48000; ++i) {
      const float v = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 48000.0f);
      pcm[2 * std::size_t(i)] = v;
      pcm[2 * std::size_t(i) + 1] = -v;
    }
    {
      engine::VideoWriter fixture_w(in_mp4, {{0, "yuv444p", "libx264", "ultrafast"}});
      fixture_w.open(w_in, h_in, t_in, 24.0,
                     {engine::AudioSourceKind::pcm_f32, {}, {}, {pcm.data(), 48000, 48000}}, 24, 1);
      const std::size_t fbytes = os::checked_rgb_bytes(1, h_in, w_in);
      for (int f = 0; f < t_in; ++f) fixture_w.write_frame(lr.data() + std::size_t(f) * fbytes);
      fixture_w.finish();
    }

    engine::VideoReader reader(in_mp4);
    engine::VideoWriterOptions wopts;
    wopts.encode = {0, "yuv444p", "libx264", "ultrafast"};
    wopts.default_audio = {engine::AudioSourceKind::copy_from_file, in_mp4, reader.probe().audio_codec, {}};
    engine::VideoWriter writer(out_mp4, std::move(wopts));
    tela_inputs in_file{};
    in_file.seed = 42;
    const engine::RenderResult r_file = pipe->render(in_file, {&reader, &writer}, st.get(), nullptr, nullptr);
    require(r_file.streamed_output && r_file.frame_count == t_in && r_file.width == w_in * 2 &&
                r_file.height == h_in * 2,
            "VideoReader->RelayVsrPipeline->VideoWriter completed");

    const engine::Clip out_clip = engine::read_clip(out_mp4, 0, 0.0);
    require(out_clip.count == t_in && out_clip.width == w_in * 2 && out_clip.height == h_in * 2 &&
                out_clip.audio_samples > 0,
            "streamed MP4 output has exact frame count, 2x dimensions, and preserved audio");

    const fs::path exe_dir = os::executable_dir();
    const fs::path tela_bin = fs::exists(exe_dir / "tela.exe") ? (exe_dir / "tela.exe") : (exe_dir / "tela");
    if (fs::exists(tela_bin)) {
      const fs::path cli_dir = root / "cli_out";
      fs::create_directories(cli_dir);
      const std::vector<std::string> argv = {
          parse::utf8_from_path(tela_bin),
          "render",
          "--upscaler",
          "relayvsr:x2:interval=8",
          "-i",
          parse::utf8_from_path(in_mp4),
          "--models",
          parse::utf8_from_path(root),
          "--name",
          "up_%w%x%h%",
          "-o",
          parse::utf8_from_path(cli_dir),
          "--metadata",
          "embed",
          "--cuda-graph=off",
          "--seed",
          "42",
      };
      os::Process proc(argv, false, true, true);
      const std::vector<std::uint8_t> cli_log = proc.read_all();
      const int cli_rc = proc.finish();
      require(cli_rc == 0,
              "CLI streamed relayvsr render exited 0: " + std::string(cli_log.begin(), cli_log.end()));
      const fs::path expected_mp4 = cli_dir / "up_64x64.mp4";
      require(fs::exists(expected_mp4),
              "CLI streamed output resolved %w%x%h% to post-upscale 64x64 filename");
      const std::optional<std::string> comment = engine::read_media_comment(expected_mp4);
      require(comment.has_value(), "CLI streamed MP4 embedded metadata comment");
      const nlohmann::json meta_j = nlohmann::json::parse(*comment);
      require(meta_j.at("width").get<int>() == w_in * 2 && meta_j.at("height").get<int>() == h_in * 2 &&
                  meta_j.at("frames").get<int>() == t_in,
              "CLI streamed MP4 metadata has exact post-upscale width/height/frames: " + *comment);
    }
  }

  {
    tela_inputs in_clean{};
    in_clean.seed = 42;
    engine::MemoryFrameSource src_base(lr.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink_base;
    (void)pipe->render(in_clean, {&src_base, &sink_base}, st.get(), nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::size_t free_before = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

    engine::MemoryFrameSource src_throw(lr.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink_throw;
    sink_throw.throw_at_ = 5;
    const std::string err = error_of([&] {
      (void)pipe->render(in_clean, {&src_throw, &sink_throw}, st.get(), nullptr, nullptr);
    });
    require(err.find("injected_sink_failure") != std::string::npos && !sink_throw.finished_,
            "mid-decode throwing FrameSink propagated cleanly without finish(): " + err);

    engine::MemoryFrameSource src_after(lr.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink_after;
    const engine::RenderResult res_after = pipe->render(in_clean, {&src_after, &sink_after}, st.get(), nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    require(res_after.streamed_output && sink_after.finished_ && sink_after.frames_ == sink_base.frames_,
            "subsequent clean render after mid-decode throw produced bit-exact output");
    require(free_after == free_before,
            "delta_vram == 0 after mid-decode throw + clean render (before=" + std::to_string(free_before) +
                ", after=" + std::to_string(free_after) + ")");
  }

  {
    tela_inputs in_trunc{};
    in_trunc.seed = 42;
    Pass2TruncatingSource trunc_src(lr.data(), t_in, 5, w_in, h_in);
    CaptureSink trunc_sink;
    const std::string err = error_of([&] {
      (void)pipe->render(in_trunc, {&trunc_src, &trunc_sink}, st.get(), nullptr, nullptr);
    });
    require(err.find("ended early") != std::string::npos || err.find("truncated") != std::string::npos ||
                err.find("Pass-2") != std::string::npos || err.find("expected") != std::string::npos,
            "Pass-2 truncated EOF threw clear error: " + err);
    require(!trunc_sink.finished_, "Pass-2 truncated EOF must never call FrameSink::finish()");
  }
}

}

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return check::run("relayvsr_streaming_parity", [fast] {
    check::ScratchDir scratch("relayvsr_streaming_l0");
    fs::create_directories(scratch.dir / "diffusion_models");
    fs::create_directories(scratch.dir / "vae");
    const fs::path dit_path = scratch.dir / "diffusion_models" / "relayvsr_x2_lightx2v_mini.safetensors";
    const fs::path vae_path = scratch.dir / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors";
    build_mini_dit(dit_path, 2);
    build_mini_flash_vae(vae_path, 2);

    test_flash_vae_streaming_window_boundaries(vae_path, fast);
    test_flash_vae_odd_res_and_async_u8_parity(vae_path, fast);
    test_dit_streamed_vs_resident_parity(scratch.dir);
    if (!fast) test_pipeline_streaming_end_to_end(scratch.dir, dit_path);
  });
}
