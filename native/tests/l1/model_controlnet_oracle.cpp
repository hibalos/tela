#include "common/gpu_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace tela;
using bf16 = __nv_bfloat16;

constexpr const char* k_controlnet = "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors";

struct Bars {
  double rel_l2, cosine;
};

// Measured on RTX PRO 6000 (sm_120, INT8 DiT + INT8 ControlNet): c_in 1.8e-3, c_out0 7.2e-3, h_inject0 7.1e-3 rel L2,
// DiT block 0 on the same rows 7.1e-3; the control blocks must not add error beyond the DiT block's own.
constexpr Bars k_c_in{3e-3, 0.99999}, k_c_out{1e-2, 0.9999}, k_h_inject{1e-2, 0.9999};
constexpr double k_over_dit_block = 1.25;

template <class T>
std::vector<T> reorder(const layout::Layout& layout, const std::vector<T>& rows, bool is_to_engine) {
  const std::size_t width = rows.size() / std::size_t(layout.rows);
  std::vector<T> out(rows.size());
  for (int r = 0; r < layout.rows; ++r) {
    const std::size_t packed = std::size_t(r) * width, engine = std::size_t(layout.engine_row[std::size_t(r)]) * width;
    std::memcpy(&out[is_to_engine ? engine : packed], &rows[is_to_engine ? packed : engine], width * sizeof(T));
  }
  return out;
}

template <class T>
void upload(T* device, const std::vector<T>& host, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

std::vector<bf16> download(const bf16* device, int rows, cudaStream_t stream) {
  std::vector<bf16> host(std::size_t(rows) * model::hidden);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(bf16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return host;
}

double cosine(const std::vector<bf16>& got, const std::vector<float>& want) {
  double dot = 0, a = 0, b = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double x = __bfloat162float(got[i]), y = want[i];
    dot += x * y, a += x * x, b += y * y;
  }
  return dot / std::sqrt(a * b);
}

double expect_close(const char* name, const std::vector<bf16>& engine_rows, const layout::Layout& layout,
                    const Safetensors& golden, Bars bars) {
  const std::vector<bf16> ours = reorder(layout, engine_rows, false);
  const std::vector<float> oracle = check::read<float>(golden, name);
  const double error = check::rel_l2(ours, oracle), cos = cosine(ours, oracle);
  std::printf("%-10s vs FP32 oracle: rel_l2 %.3e  cosine %.7f  (bars %.0e / %.5f)\n", name, error, cos, bars.rel_l2,
              bars.cosine);
  check::require(error <= bars.rel_l2 && cos >= bars.cosine, std::string(name) + " is over the bar");
  return error;
}

model::Block load_dit_block0(Heap& heap, cudaStream_t stream) {
  const std::filesystem::path path = check::checkpoint();
  const Safetensors file(path);
  const lora::Stack stack;
  std::optional<Safetensors> overlay;
  const model::detail::Load l = model::detail::make_load(path, file, stack, heap, stream, {}, overlay);
  model::Block block;
  model::detail::load_block_header(l, 0, block);
  const std::pair<const char*, std::pair<int, int>> linears[4] = {
      {"attn.qkv_proj", {3 * model::heads * model::head_dim, model::hidden}},
      {"attn.out_proj", {model::hidden, model::heads * model::head_dim}},
      {"mlp.fc1", {2 * model::ffn, model::hidden}},
      {"mlp.fc2", {model::hidden, model::ffn}}};
  linear::Weight* slots[4] = {&block.qkv, &block.out, &block.fc1, &block.fc2};
  for (int j = 0; j < 4; ++j)
    *slots[j] = model::detail::load_linear(
        l, {std::string("diffusion_model.blocks.0.") + linears[j].first, linears[j].second.first, linears[j].second.second},
        linear::Format::int8);
  gpu::sync_setup(stream);
  return block;
}

model::Request make_request(const Safetensors& golden) {
  std::vector<layout::Segment> segments;
  const std::vector<std::int32_t> table = check::read<std::int32_t>(golden, "segments");
  for (std::size_t i = 0; i < table.size(); i += 6)
    segments.push_back({table[i], table[i + 1], layout::Kind(table[i + 2]), table[i + 3], table[i + 4], table[i + 5]});
  model::Request r;
  r.layout = layout::regroup(segments, check::read<double>(golden, "positions"), check::read<std::uint8_t>(golden, "tags"));
  int ref_rows = 0;
  for (const layout::Segment& s : segments) {
    if (s.kind == layout::Kind::ref_img) ref_rows += s.end - s.begin;
    if (s.kind == layout::Kind::audio) r.audio_t = (s.end - s.begin) / 2;
    if (s.kind == layout::Kind::video) r.video_t = s.t, r.video_h = 2 * s.h, r.video_w = 2 * s.w;
  }
  r.text.assign(std::size_t(segments.front().end) * model::text_dim, __float2bfloat16(0.f));
  r.cond_video.assign(std::size_t(ref_rows) * model::video_in, 0.f);
  r.video.assign(std::size_t(model::latent_channels) * r.video_t * r.video_h * r.video_w, 0.f);
  r.audio.assign(std::size_t(model::audio_in) * model::audio_streams * r.audio_t, 0.f);
  r.noise_video = r.clean_video = r.video;
  r.noise_audio = r.clean_audio = r.audio;
  r.sigmas = {1.f, 0.f};
  r.sampler = model::Sampler::euler;
  r.shift_video = model::shift_video, r.shift_audio = model::shift_audio;
  r.control_latent = check::read<float>(golden, "control_latent");
  r.control.strength = check::read<float>(golden, "strength")[0];
  r.min_timesteps = int(check::read<float>(golden, "t_values").size());
  r.min_ranges = int(segments.size());
  return r;
}

model::Modulation make_modulation(const Safetensors& golden, const layout::Layout& layout) {
  model::Modulation mod;
  mod.timesteps = check::read<float>(golden, "t_values");
  const std::vector<std::int32_t> table = check::read<std::int32_t>(golden, "mod_segments");
  for (std::size_t i = 0; i < table.size(); i += 3) {
    const int begin = layout.engine_row[std::size_t(table[i])];
    mod.ranges.push_back({begin, begin + table[i + 1] - table[i], table[i + 2]});
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  return mod;
}

}  // namespace

int main() {
  return test_gpu::run("model_controlnet_oracle", [] {
    const Safetensors golden(check::data("controlnet/union2_int8_block0.safetensors"));
    model::Model model;
    model.profile = gpu::pick(gpu::read(0), {});
    if (model.profile.precision.weights != linear::Format::int8) throw check::Skip{"the oracle case runs an INT8 DiT"};
    gpu::Stream stream = gpu::Stream::create(false);
    model.controlnet = model::controlnet::load(check::model(k_controlnet), linear::Format::int8, stream);

    const model::Request request = make_request(golden);
    const layout::Layout& layout = request.layout;
    const plan::Settings attention{};
    model.plan = plan::open(attention);
    model::prepare(model, request, attention, 0, stream);
    model::Buffers& b = model.buffers;
    plan::begin(attention, layout.plan, model::k_plan_dims, model.plan, b.plan_state, stream);
    const model::Block dit_block0 = load_dit_block0(model.heap, stream);
    const model::Modulation mod = make_modulation(golden, layout);
    check::require(b.timesteps >= int(mod.timesteps.size()) && b.range_count >= int(mod.ranges.size()),
                   "prepare sized the modulation tables for the oracle case");
    upload(b.curve, check::read<float>(golden, "t_emb"), stream);
    upload(b.ranges, std::vector<norm::Range>(mod.ranges.begin(), mod.ranges.end()), stream);
    upload(b.rope, reorder(layout, check::read<bf16>(golden, "rope"), true), stream);
    upload(b.h, reorder(layout, check::read<bf16>(golden, "h_in"), true), stream);
    upload(b.control_latent, request.control_latent, stream);

    model::controlnet::begin(model, request, layout, stream);
    expect_close("c_in", download(b.control_c, layout.rows, stream), layout, golden, k_c_in);

    const plan::Position at{.step = 0, .steps = 1, .block = 0, .blocks = model::block_count, .layout = &layout.plan};
    model::run_block(model, dit_block0, at, mod, attention, b.h, stream, &layout);
    const std::vector<bf16> h_block0 = download(b.h, layout.rows, stream);
    const double dit_error = expect_close("h_block0", h_block0, layout, golden, k_h_inject);
    model::controlnet::inject(model, request, 0, at, mod, layout, stream);
    const double control_error = expect_close("c_out0", download(b.control_c, layout.rows, stream), layout, golden, k_c_out);
    check::require(control_error <= k_over_dit_block * dit_error, "control block 0 adds error beyond the DiT block's own");
    const std::vector<bf16> h_inject0 = download(b.h, layout.rows, stream);
    expect_close("h_inject0", h_inject0, layout, golden, k_h_inject);

    double audio_delta = 0, moved = 0;
    for (const layout::Segment& s : layout.segments) {
      const bool is_audio = !model::controlnet::receives_skip(s.kind);
      const std::size_t first = std::size_t(layout.engine_row[std::size_t(s.begin)]) * model::hidden;
      for (std::size_t i = first; i < first + std::size_t(s.end - s.begin) * model::hidden; ++i) {
        const double d = std::fabs(double(__bfloat162float(h_inject0[i])) - double(__bfloat162float(h_block0[i])));
        (is_audio ? audio_delta : moved) = std::max(is_audio ? audio_delta : moved, d);
      }
    }
    std::printf("audio rows max |h_inject0 - h_block0| = %g, other rows max %g\n", audio_delta, moved);
    check::require(audio_delta == 0.0, "the control skip must leave audio rows bit-exact");
    check::require(moved > 0.0, "the control skip must move the non-audio rows");

    plan::close(model.plan);
    model.controlnet.reset();
  });
}
