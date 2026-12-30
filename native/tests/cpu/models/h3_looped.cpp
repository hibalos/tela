#include "common/test_support.h"

#include "models/h3/dit_graph.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/grain.h"
#include "models/h3/looped.h"
#include "models/h3/options.h"
#include "models/h3/pipeline/internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>

namespace {

using namespace tela;
using namespace tela::model;
using namespace tela::model::looped;
using check::require;

Options parsed(std::initializer_list<std::string_view> pairs) {
  return model::parse(std::span(pairs.begin(), pairs.size()));
}

void options_and_schedule() {
  for (float multiplier : {0.f, 1.25f, 2.f}) {
    constexpr std::array<float, 5> logits{-3.f, -0.5f, 0.f, 0.25f, 4.f};
    auto gates = logits;
    scale_alpha(gates, multiplier);
    for (std::size_t i = 0; i < gates.size(); ++i)
      require(std::abs(gates[i] - std::tanh(double(logits[i])) * multiplier) < 2.e-7, "scaled write-back gate");
  }
  LoopedSettings plain;
  require(plain.tail_mode() == TailMode::off && plain.grain_strength() == 0.f, "ordinary H3 defaults");
  auto o = parsed({"looped-adapter=a.safetensors"});
  require(o.looped.loops == 3 && o.looped.xsa && o.looped.tail_steps == 12 &&
          o.looped.tail_mode() == TailMode::carry_step1 && o.looped.grain_strength() == 0.85f, "looped defaults");
  check::TempDir tmp;
  o.looped.adapter = tmp.child("looped_adapter/a.safetensors");
  auto pi = tmp.child("pih3_step23_aligned/diffusion_pytorch_model.safetensors");
  for (const auto& p : {o.looped.adapter, pi}) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p).put('x');
  }
  resolve_looped(o, {}, false);
  require(o.looped.pih3 == pi && o.pack.sampler == Sampler::euler && o.pack.knots.size() == 5, "aligned model");
  int i = 0;
  for (double u : {1., 5. / 7., 3. / 7., 1. / 7., 0.})
    require(std::abs(o.pack.knots[i++] - 12 * u / (1 + 11 * u)) < 1e-6, "video sigma");
  resolve_looped(o, {}, false);
  o.pack.knots[2] = 0.2f;
  require(!check::error_of([&] { resolve_looped(o, {}, false); }).empty(), "incompatible knots");
  auto s = parsed({"looped-pih3=pi.safetensors", "looped-loops=0", "audio-tail=off", "grain-stabilize=0.4",
                   "looped-xsa=off", "looped-lora-scale=0.75", "looped-alpha-mult=1.25"}).looped;
  require(s.hybrid() && !s.recurrent() && !s.xsa && s.lora_scale == 0.75f && s.alpha_mult == 1.25f &&
          s.grain_strength() == 0.4f && s.tail_mode() == TailMode::off, "hybrid overrides");
  s = parsed({"audio-tail=v2a_fresh", "audio-tail-kv=proxy_gpu_int8", "audio-tail-proxy-edge=384",
              "audio-tail-steps=6", "audio-tail-solver=ab2"}).looped;
  require(s.tail_mode() == TailMode::v2a_fresh && s.kv == TailKv::proxy_gpu_int8 &&
          s.proxy_edge == 384 && s.tail_steps == 6 && s.ab2, "tail settings");
  for (auto bad : {"looped-loops=5", "looped-loops=-1", "audio-tail-steps=0", "audio-tail-kv=cpu",
                   "grain-stabilize=1.1", "audio-tail-solver=heun", "audio-tail-proxy-edge=-2"})
    require(!check::error_of([&] { parsed({bad}); }).empty(), bad);
}

void guards() {
  models::h3::RenderState state;
  state.request.audio_t = 2;
  state.eff_pack.audio_mode = engine::AudioMode::generate;
  Bf weight{};
  StepHead head{};
  head.video_w = &weight;
  const auto rejects = [&](const LoopedSettings& settings, std::string_view reason) {
    try {
      (void)models::h3::validate_tail(settings, head, state);
    } catch (const engine::ValidationError& e) {
      return std::string_view(e.what()).find(reason) != std::string_view::npos;
    }
    return false;
  };
  const auto recurrent = parsed({"looped-adapter=a.safetensors", "audio-tail=off"}).looped;
  const auto hybrid = parsed({"looped-pih3=pi.safetensors"}).looped;
  const auto fresh = parsed({"audio-tail=v2a_fresh"}).looped;
  const auto carry = parsed({"audio-tail=carry_step1"}).looped;
  for (const auto kind : {HeadKind::pdd, HeadKind::horizon_basis}) {
    head.kind = kind;
    for (const auto& settings : {recurrent, hybrid, carry, fresh})
      require(rejects(settings, "PDD"), "dynamic head accepted");
    require(!models::h3::validate_tail({}, head, state), "plain dynamic head rejected");
  }
  head.kind = HeadKind::plain;
  require(models::h3::validate_tail(hybrid, head, state), "generated audio defaults to carry");
  state.wplan = engine::plan_windows(37, 207, 0, 0, 0, [](int t) { return engine::WindowFit{t <= 17, 1234}; });
  require(state.wplan.auto_windowed && state.wplan.is_windowed(), "auto-windowed fixture");
  state.request = {};
  for (const auto& settings : {recurrent, hybrid, carry, fresh})
    require(rejects(settings, "single window"), "windowed request reached generation");
  state.wplan = {};
  state.request.audio_t = 2;
  state.eff_pack.audio_mode = parsed({"audio=none"}).pack.audio_mode;
  require(!models::h3::validate_tail(hybrid, head, state), "implicit tail for muted output");
  require(rejects(fresh, "generated audio"), "explicit muted audio tail");
  state.eff_pack.audio_mode = engine::AudioMode::generate;
  state.request.mask_audio = {1.f, 0.f};
  require(!models::h3::validate_tail(hybrid, head, state), "implicit tail for masked audio");
  check::TempDir tmp;
  const auto adapter = tmp.child("a.safetensors");
  std::ofstream(adapter).put('x');
  for (const bool standalone : {false, true}) {
    Options opts;
    if (standalone) opts.looped = fresh;
    else opts.looped.adapter = adapter;
    opts.capture_hessians = tmp.child("capture");
    require(check::error_of([&] { resolve_looped(opts, {}, false); }).find("capture-hessians") != std::string::npos,
            "Hessian capture allowed");
  }
}

void proxy_coordinates() {
  using layout::Kind;
  const layout::Segment parts[] = {{0, 1, Kind::text}, {1, 3, Kind::cond_audio}, {3, 7, Kind::ref_audio},
                                   {7, 8, Kind::ref_img, 1, 1, 1}, {8, 10, Kind::ref_audio, 0, 0, 0, false, true},
                                   {10, 14, Kind::audio}, {14, 22, Kind::video, 1, 2, 4}};
  std::vector<double> positions(22 * 3);
  std::iota(positions.begin(), positions.end(), 0.);
  Request r;
  r.video_t = 1;
  r.video_h = 4;
  r.video_w = 8;
  r.cond_video.resize(video_in);
  r.layout = layout::regroup(parts, positions, std::array<std::uint8_t, 1>{1});
  models::h3::proxy_layout(r, 2, 4);
  const auto xs = layout::spatial_axis(4, 2, 4);
  for (int i = 0; i < 14; ++i) {
    const auto start = r.layout.engine_row[i] * 3;
    const bool target = i == 1 || i == 2 || i >= 8;
    const double x = i == 1 || i == 8 || i == 10 || i == 11 ? xs.front() : xs.back();
    require(r.layout.positions[start] == positions[3 * i] && r.layout.positions[start + 1] == positions[3 * i + 1] &&
            r.layout.positions[start + 2] == (target ? x : positions[3 * i + 2]), "proxy changed independent RoPE");
  }
}

void cache_budget() {
  constexpr std::size_t gib = 1ull << 30, budget = 12 * gib;
  require(proxy_edge(budget) == 256 && proxy_edge(18 * gib) == 384 && proxy_edge(9 * gib) == 192, "proxy policy");
  require(proxy_edges(18 * gib, 0) == std::vector<int>{384, 256, 192}, "18 GiB proxy step-down");
  require(proxy_edges(budget, 0) == std::vector<int>{256, 192}, "12 GiB proxy step-down");
  require(proxy_edges(9 * gib, 0) == std::vector<int>{192}, "9 GiB proxy step-down");
  require(proxy_edges(budget, 384) == std::vector<int>{384}, "explicit proxy edge preserved");
  using layout::Kind;
  constexpr int frames = 13, text = 256, start = text + 4;
  constexpr int rows = start + frames * 24 * 42;
  const layout::Segment parts[] = {{0, text, Kind::text}, {text, start, Kind::audio},
                                   {start, rows, Kind::video, frames, 24, 42}};
  Request r;
  require(!r.require_vram_fit, "default request fit flag");
  r.layout = layout::regroup(parts, std::vector<double>(3 * rows), std::vector<std::uint8_t>(text));
  Run run;
  r.loop = &run;
  LoopedSettings opts;
  // Actual KV geometry with a 2 GiB workspace and 384 MiB streamed INT8 blocks.
  const auto estimate = [&](KvShape shape) {
    constexpr std::size_t block = 384ull << 20;
    std::array<std::size_t, block_count> sizes;
    sizes.fill(block);
    const vram::Option option{.fixed_bytes = shape.bytes() * block_count, .workspace_bytes = 2 * gib};
    const auto plan = vram::pick(budget, sizes, std::span(&option, 1), 24., 0.5);
    return PlanFit{budget, plan.peak_bytes, plan.resident_blocks * block, plan.index >= 0,
                   plan.resident_blocks == block_count};
  };
  const auto tight = [&] { return estimate(run.cache.shape); };
  int attempts = 0;
  const auto proxy = [&] {
    ++attempts;
    const auto full = tight();
    require(full.fits && full.resident_bytes < 3 * gib, "full INT8 must fit with little DiT residency");
    for (int edge : proxy_edges(budget, 0)) {
      auto shape = run.cache.shape;
      const auto [h, w] = proxy_size(768, 1344, edge);
      shape.video = frames * (h / (patch * latent_pixels)) * (w / (patch * latent_pixels));
      if (estimate(shape).accepts_cache(true)) return true;
    }
    return false;
  };
  require(models::h3::choose_cache(opts, false, r, tight, proxy) == "proxy_gpu_int8" && attempts == 1,
          "auto should preserve DiT residency on 12 GiB");
  int stepped_edge = 0;
  const auto ref_step_down = [&] {
    for (int edge : proxy_edges(budget, 0)) {
      auto shape = run.cache.shape;
      shape.keep += 4400;
      const auto [h, w] = proxy_size(768, 1344, edge);
      shape.video = frames * (h / (patch * latent_pixels)) * (w / (patch * latent_pixels));
      if (estimate(shape).accepts_cache(true)) {
        stepped_edge = edge;
        return true;
      }
    }
    return false;
  };
  require(models::h3::choose_cache(opts, false, r, tight, ref_step_down) == "proxy_gpu_int8" && stepped_edge == 192,
          "Ref2VA proxy should step down from 256 to 192");
  opts.kv = TailKv::gpu_int8;
  require(models::h3::choose_cache(opts, false, r, tight, proxy) == "gpu_int8" && attempts == 1, "explicit KV override");
  opts.kv = TailKv::proxy_gpu_int8;
  for (const char* error : {"cancelled", "CUDA launch failure"}) {
    const auto propagate = [&] { models::h3::choose_cache(opts, false, r, tight, [&]() -> bool {
      throw std::runtime_error(error);
    }); };
    require(check::error_of(propagate) == error, "proxy swallowed execution failure");
  }
  const auto no_cache = [&] { return PlanFit{budget, 8 * gib, 0, !run.cache.enabled(), false}; };
  const auto exhausted = []() -> bool { throw admission::Exhausted({admission::ResourceKind::device, 0}, "capacity"); };
  require(models::h3::choose_cache(opts, false, r, no_cache, exhausted) == "recompute" && !run.cache.enabled(),
          "recoverable proxy failure did not recompute");
  const auto oom = [] { return PlanFit{123, 456, 0, false, false}; };
  const auto p1_msg = check::error_of([&] { oom().require_fit("audio tail phase 1"); });
  require(p1_msg.find("audio tail phase 1") != std::string::npos && p1_msg.find("456 bytes") != std::string::npos,
          "phase 1 fail-closed message");
  for (const auto mode : {TailKv::automatic, TailKv::recompute}) {
    opts.kv = mode;
    const auto msg = check::error_of([&] { models::h3::choose_cache(opts, false, r, oom, exhausted); });
    require(msg.find("456 bytes") != std::string::npos && msg.find("123 bytes") != std::string::npos, "recompute OOM");
  }
}

void fifo() {
  std::array<std::byte, block_count * 4> data{};
  for (int loops = 1; loops <= 4; ++loops) {
    const auto order = visits(22, 38, loops);
    const int count = block_count + 16 * (loops - 1);
    require(int(order.size()) == count, "core length");
    for (int i = 0; i < count; ++i) {
      const int p = i < 22 || i >= 22 + loops * 16 ? -1 : (i - 22) / 16;
      const int b = i < 22 ? i : p >= 0 ? 22 + (i - 22) % 16 : i - (loops - 1) * 16;
      require(order[i].block == b && order[i].pass == p, "block and pass");
    }
    for (int resident = 0; resident <= block_count; ++resident) {
      for (int stride : {1, 4}) {
        const auto base = Pieces::uniform(data.data(), 1, (block_count - resident) * stride);
        const auto pieces = expand(base, order, resident, stride);
        RingWindow window{int(pieces.copies.size()), 2};
        int next = 0;
        for (auto visit : order) {
          if (visit.block < resident) continue;
          for (int j = 0; j < stride; ++j) {
            while (window.can_issue()) window.next_issue();
            window.check_acquire_range(next);
            window.check_acquired(next);
            require(pieces.copies[next][0].host == data.data() + (visit.block - resident) * stride + j, "FIFO source");
            window.check_release(next++);
            ++window.released;
          }
        }
        require(next == window.count, "all pieces consumed");
      }
    }
  }
  require(visits(0, block_count, 2).size() == block_count * 2, "configurable interval");
  require(!check::error_of([] { visits(38, 22, 3); }).empty(), "invalid interval");
}

void tail() {
  for (bool fresh : {false, true}) {
    auto sigma = tail_sigmas(fresh, 12);
    for (int i = 0; i <= 12; ++i) {
      const double u = (fresh ? 1. : 3. / 7.) * (12 - i) / 12;
      require(std::abs(sigma[i] - 3 * u / (1 + 2 * u)) < 1e-6, "audio sigma");
    }
    Request r;
    r.noise_audio = {1.f, 2.f};
    Result result;
    result.audio = {3.f, 4.f};
    result.audio_state = {5.f, 6.f};
    result.video = {7.f, 8.f};
    Run run;
    LoopedSettings s;
    s.tail = fresh ? TailMode::v2a_fresh : TailMode::carry_step1;
    prepare_tail(r, run, s, result);
    require(r.video == result.video && r.audio == (fresh ? r.noise_audio : result.audio_state) &&
            r.sigmas == sigma && run.tail && !run.uses_pi(2) && run.loops == 0, "tail reset");
  }
  using layout::Kind;
  const layout::Segment segments[] = {{0, 2, Kind::text}, {2, 4, Kind::cond_audio}, {4, 5, Kind::ref_img, 1, 1, 1},
                                      {5, 9, Kind::audio}, {9, 15, Kind::video, 1, 2, 3}};
  std::vector<double> positions(45);
  std::iota(positions.begin(), positions.end(), 0.);
  auto layout = layout::regroup(segments, positions, std::array<std::uint8_t, 2>{1, 0});
  Cache cache;
  cache.layout_for(layout);
  require(cache.shape.video == 6 && cache.shape.keep == 3 && cache.audio.rows == 6, "split KV");
  require(cache.indices[layout.engine_row[4]] == 2 && cache.indices[layout.engine_row[5]] == -1 &&
          cache.indices[layout.engine_row[14]] == 8 && cache.audio.positions[6] == 15., "KV row remap");
  Request req;
  Run run;
  req.loop = &run;
  req.layout = std::move(layout);
  req.audio_t = 2;
  run.tail = true;
  run.cache = std::move(cache);
  auto view = step_view(req, {0, 0, 0.75f, 0.5f});
  const auto initial = assign_modulation(req, view);
  require(view.layout == &req.layout && !view.sigmas.video && initial.timesteps[initial.video_t] == 1.f &&
          initial.timesteps[initial.audio_t] == 0.25f, "fixed visual clock");
  view = step_view(req, {1, 0, 0.5f, 0.25f});
  const auto replay = assign_modulation(req, view);
  require(view.layout == &run.cache.audio && replay.row_mod.size() == 6 && replay.ranges.size() == 2 &&
          replay.timesteps[replay.audio_t] == 0.5f && replay.row_mod[0] != replay.row_mod[2], "audio replay clock");
  plan::Settings attn;
  attn.variant = plan::Variant::spark;
  attn.step_cache = plan::StepCache::tea;
  attn.cuda_graph = plan::CudaGraph::on;
  const auto effective = effective_step_attention(req, attn);
  require(effective.variant == plan::Variant::dense && effective.step_cache == plan::StepCache::off, "dense tail");
  const auto m = std::make_unique<Model>();
  const auto gate = check_graph_gate(*m, req, 1, 12, 0.5f, attn, nullptr);
  require(!gate.eligible && std::string_view(gate.reason.label) == "request_adapters", "tail captured");
  run.cache.shape.storage = Storage::int8;
  const auto all = run.bytes(req.layout.rows, req.audio.size(), 4);
  run.cache.offload = true;
  const auto staged = run.bytes(req.layout.rows, req.audio.size(), 4);
  auto group = run.cache.shape;
  group.group_heads = heads / 4;
  require(all - staged == group.bytes() * (4 * block_count - 1), "one staged host group");
  require(run.cache.shape.group_heads == heads, "measurement mutated bound KV geometry");
  require(proxy_size(768, 1344, 384) == std::pair{384, 672}, "proxy resolution");
  require(proxy_size(768, 1344, 256) == std::pair{256, 448}, "low VRAM proxy");
  os::HostCapacity cap;
  cap.memory = {1024, 1024, 800};
  cap.pin_limit_bytes = 750;
  cap.pin_headroom_bytes = 100;
  require(fits_host(700, cap, 50) && !fits_host(701, cap, 0) && !fits_host(700, cap, 51), "pin admission");
}

void tail_sigma_lora() {
  const auto sigma_factors = [](float lo, float hi) {
    lora::Factors f{};
    f.scale = 1.f;
    f.strength = 1.f;
    f.sigma = {lo, hi};
    return std::vector<lora::Factors>{f};
  };
  const auto carry = tail_sigmas(false, 12), fresh = tail_sigmas(true, 12);
  require(std::abs(carry[0] - 0.6923077f) < 1e-5f && fresh[0] == 1.f && carry.back() == 0.f, "tail sigma endpoints");

  std::vector<lora::Factors> ungated(1);
  ungated[0].scale = 1.f;
  require(!models::h3::tail_sigma_regime_changes(ungated, fresh), "ungated LoRA keeps tail regime");
  const auto hi_gate = sigma_factors(0.76f, 1.f);
  const auto cross_carry = sigma_factors(0.3f, 1.f);
  require(!models::h3::tail_sigma_regime_changes(hi_gate, carry), "carry tail stays below 0.76 gate");
  require(models::h3::tail_sigma_regime_changes(hi_gate, fresh), "fresh tail crosses 0.76 gate");
  require(models::h3::tail_sigma_regime_changes(cross_carry, carry), "carry tail crosses 0.3 gate");

  // Only evaluation points 0..steps-1 count: terminal sigma=0 is never evaluated.
  const auto above_zero = sigma_factors(0.001f, 1.f);
  require(!models::h3::tail_sigma_regime_changes(above_zero, carry), "terminal sigma excluded from regime check");

  using layout::Kind;
  const layout::Segment segments[] = {{0, 2, Kind::text}, {2, 6, Kind::audio}, {6, 22, Kind::video, 1, 4, 4}};
  Request r;
  r.layout = layout::regroup(segments, std::vector<double>(22 * 3), std::vector<std::uint8_t>(2));
  Run run;
  r.loop = &run;
  r.sigmas = carry;
  LoopedSettings settings;
  settings.kv = TailKv::gpu_int8;
  settings.tail_steps = 12;
  constexpr std::size_t gib = 1ull << 30;
  const auto fit = [&] { return PlanFit{12 * gib, 4 * gib, 8 * gib, true, true}; };
  int proxy_calls = 0;
  const auto proxy = [&] { ++proxy_calls; return true; };
  require(models::h3::choose_cache(settings, false, r, fit, proxy, hi_gate) == "gpu_int8" && run.cache.enabled() &&
              proxy_calls == 0,
          "constant sigma regime keeps KV cache");
  require(models::h3::choose_cache(settings, false, r, fit, proxy, ungated) == "gpu_int8" && run.cache.enabled(),
          "ungated LoRA keeps KV cache");
  require(models::h3::choose_cache(settings, false, r, fit, proxy, cross_carry) == "recompute" && !run.cache.enabled() &&
              proxy_calls == 0,
          "mid-tail regime change forces recompute without proxy");

  r.sigmas = fresh;
  require(models::h3::choose_cache(settings, false, r, fit, proxy, hi_gate) == "recompute" && !run.cache.enabled(),
          "fresh mid-tail regime change forces recompute");
}

void grain() {
  // Compare parallel blur across stripe boundaries with a single-row oracle.
  std::vector<std::uint8_t> reference;
  for (int height : {1, 128}) {
    constexpr int width = 37, count = 9, stride = width * 3;
    engine::MemoryFrameSink output;
    models::h3::GrainSink sink(output, 0.85f);
    sink.open(width, height, count, 24.);
    std::vector<std::uint8_t> frame(height * stride);
    for (int i = 0; i < count; ++i) {
      for (int j = 0; j < int(frame.size()); ++j) frame[j] = 115 + ((j % stride * 31 + i * 7) % 22);
      sink.write_frame(frame.data());
    }
    sink.finish();
    const auto& frames = output.frames();
    if (height == 1) reference.assign(frames.begin(), frames.end());
    for (int i = 0; i < count * height; ++i) {
      const auto* row = frames.data() + i * stride;
      require(std::equal(row, row + stride, reference.data() + (i / height) * stride), "grain stripe boundary");
    }
  }
  for (int count : {1, 2, 9}) {
    engine::MemoryFrameSink output;
    models::h3::GrainSink sink(output, 0.85f);
    sink.open(5, 5, count, 24.);
    std::array<std::uint8_t, 75> rgb{};
    for (int i = 0; i < count; ++i) {
      rgb.fill(128);
      rgb[36] = i % 2 ? 134 : 122;
      sink.write_frame(rgb.data());
    }
    sink.finish();
    require(output.is_finished() && output.frame_count() == count, "grain flush");
    for (int i = 0; i < count; ++i) {
      const auto* frame = output.frames().data() + i * rgb.size();
      require(frame[37] == 128 && frame[38] == 128, "constant channels");
      const int before = i % 2 ? 134 : 122;
      require(count < 3 ? frame[36] == before : std::abs(frame[36] - 128) < 6, "temporal filtering");
    }
  }
}

void weights(const char* adapter, const char* pi) {
  LoopedSettings s;
  s.adapter = adapter;
  s.pih3 = pi;
  Run run;
  run.open(s);
  require(run.start == 22 && run.end == 38 && run.weight_bytes > 0 && run.gated, "v2.1 metadata");
  for (int b = 0; b < block_count; ++b) {
    auto& layer = run.aligned[b];
    require(layer.adaln && layer.branch[0].empty(), "aligned AdaLN");
    for (int slot = 1; slot < 4; ++slot)
      require(layer.branch[slot].size() == 1 && layer.branch[slot][0].lora.rank == 64, "aligned rank");
  }
  require(!run.uses_pi(1) && run.uses_pi(2) && run.uses_pi(3) && !run.uses_pi(4), "step switch");
  auto model = std::make_unique<Model>();
  model->profile.precision.weights = linear::Format::int8;
  for (int groups : {1, 2, 4}) {
    const auto sc = model::detail::measure_dit_scratch(*model, 37760, 320, 0, plan::Settings{}, 0,
                                                       {1024, groups, false, true, RingMode::linear_2slot}, &run);
    require(sc.attn_scratch > 0 && sc.mlp_scratch > 0 && sc.head_groups == groups, "adapter scratch plan");
  }
  auto& core = run.core[22];
  require(core.shared.rank == 32 && core.audio.rank == 16 && core.passes[0].branch[0].size() == 3 &&
          core.passes[1].branch[0].size() == 6, "recurrent branches");
}

}

int main(int argc, char** argv) {
  return check::run("h3_looped", [&] {
    options_and_schedule();
    guards();
    proxy_coordinates();
    cache_budget();
    tail_sigma_lora();
    fifo();
    tail();
    grain();
    if (argc == 3) weights(argv[1], argv[2]);
    else require(argc == 1, "expected adapter and pi-H3 paths");
  });
}
