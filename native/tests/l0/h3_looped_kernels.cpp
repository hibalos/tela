#include "common/h3_dit.h"
#include "core/capacity.h"

#include "models/h3/config.h"
#include "models/h3/looped.h"
#include "models/h3/options.h"
#include "models/h3/ref_lora.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <numeric>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
using namespace tela::model::looped;
using test_gpu::DeviceBuf;
using check::require;

std::vector<Bf> pattern(int count, int seed) {
  std::vector<Bf> x(count);
  for (int i = 0; i < count; ++i) x[i] = Bf(float((i * seed + i / 7) % 89 - 44) / 32.f);
  return x;
}

void close_bf(Bf actual, double expected) {
  const double rounded = float(Bf(float(expected)));
  require(std::abs(float(actual) - rounded) <= 0.008 * std::abs(rounded) + 1.e-6, "BF16 oracle mismatch");
}

void recurrence() {
  constexpr int width = 576, rows = 3, n = rows * width;
  auto entry = pattern(n, 3), cur = pattern(n, 7);
  std::vector<float> a(width);
  for (int i = 0; i < width; ++i) a[i] = std::tanh(float(i % 9 - 4) / 7.f);
  DeviceBuf<Bf> e(entry), h(cur), prev(n), anchor(n), dn(n);
  DeviceBuf<float> alpha(a);
  DeviceBuf<std::uint8_t> kinds(std::vector<std::uint8_t>{1, 2, 0});
  History state{e.ptr, prev.ptr, anchor.ptr, dn.ptr};
  auto last = entry;
  for (int pass = 1; pass <= 2; ++pass) {
    reenter(state, h.ptr, rows, width, 0.375f, pass == 1, nullptr);
    auto mix = anchor.download(), delta = dn.download(), saved = prev.download(), input = h.download();
    auto after = pattern(n, pass + 11);
    h.upload(after);
    write_back(h.ptr, state, rows, width, alpha.ptr, -0.25f, kinds.ptr, nullptr);
    const auto updated = h.download();
    for (int r = 0; r < rows; ++r) {
      double e2 = 0., d2 = 0., a2 = 0.;
      auto blend = [&](int i) { return 0.625 * float(entry[i]) + 0.375 * float(cur[i]); };
      for (int i = r * width; i < (r + 1) * width; ++i) {
        e2 += std::pow(float(entry[i]), 2);
        d2 += std::pow(float(cur[i]) - float(last[i]), 2);
        a2 += std::pow(blend(i), 2);
      }
      for (int i = r * width; i < (r + 1) * width; ++i) {
        require(float(input[i]) == float(mix[i]) && float(saved[i]) == float(cur[i]), "history mismatch");
        close_bf(mix[i], blend(i) * std::sqrt((e2 / width + 1.e-6) / (a2 / width + 1.e-6)));
        close_bf(delta[i], (float(cur[i]) - float(last[i])) / std::sqrt(d2 / width + 1.e-6));
        const double scale = r == 1 ? -0.25 : a[i % width];
        close_bf(updated[i], float(cur[i]) + scale * (float(after[i]) - float(mix[i])));
      }
    }
    last = cur;
    cur = updated;
  }
}

void ram_projection(int rank) {
  constexpr int rows = 67, width = 64, chunk = 32;
  const auto h = pattern(rows * width, 17), delta = pattern(rows * width, 29);
  std::vector<Bf> down(rank * width, Bf(0.f)), up(2 * width * rank, Bf(0.f)), bias(rank * 2, Bf(0.f));
  for (int i = 0; i < rank; ++i) {
    down[i * width + i] = Bf(0.5f);
    bias[rank + i] = Bf(float(i % 7) / 8.f);
  }
  for (int i = 0; i < 2 * width; ++i) up[i * rank + i % rank] = Bf(i < width ? 0.25f : -0.5f);
  DeviceBuf<Bf> x(h), d(delta), a(down), b(up), c(bias), scratch(chunk * (rank + 2 * width));
  modulate(x.ptr, d.ptr, rows, width, {a.ptr, c.ptr, b.ptr, rank}, 1, 0.5f, scratch.ptr, chunk, nullptr);
  const auto got = x.download();
  for (int i = 0; i < rows * width; ++i) {
    const float v = 0.5f * float(delta[i / width * width + i % rank]) + float(bias[rank + i % rank]);
    const double z = float(Bf(v / (1.f + std::exp(-v))));
    close_bf(got[i], float(h[i]) * (1. + 0.5 * std::tanh(z / 4.)) + 0.5 * std::tanh(-z / 2.));
  }
}

void gated_attention(int out_stride, int v_stride) {
  constexpr int rows = 5, group = 3;
  const auto h = pattern(rows * out_stride, 11);
  auto v = pattern(rows * v_stride, 9);
  std::fill_n(v.begin(), head_dim, Bf(0.f));
  const std::vector<std::uint8_t> kind = {1, 0, 2, 1, 1};
  DeviceBuf<std::uint8_t> k(kind);
  DeviceBuf<Bf> out(h), values(v);
  xsa(out.ptr, values.ptr, rows, group, out_stride, v_stride, k.ptr, 0.625f, nullptr);
  const auto got = out.download();
  for (int r = 0; r < rows; ++r)
    for (int start = 0; start < out_stride; start += head_dim) {
      const int o = r * out_stride + start, p = r * v_stride + start;
      const bool active = kind[r] == 1 && start < group * head_dim;
      double dot = 0., norm = 0.;
      if (active)
        for (int i = 0; i < head_dim; ++i) {
          dot += float(h[o + i]) * float(v[p + i]);
          norm += float(v[p + i]) * float(v[p + i]);
        }
      for (int i = 0; i < head_dim; ++i) {
        if (!active) require(float(got[o + i]) == float(h[o + i]), "XSA touched non-video or adjacent head");
        else close_bf(got[o + i], float(h[o + i]) - 0.625 * dot / std::max(norm, 1.e-6) * float(v[p + i]));
      }
    }
}

void kv(Storage storage) {
  constexpr int keep = 3, video = 19, group = 2, rows = keep + video;
  const KvShape shape{keep, video, group, storage};
  const auto input = pattern(int(shape.elements()), 31);
  DeviceBuf<Bf> src(input), dst(shape.elements());
  DeviceBuf<std::byte> packed(shape.bytes());
  dst.poison_nan();
  store_kv(packed.ptr, src.ptr, shape, nullptr);
  restore_kv(dst.ptr, packed.ptr, shape, nullptr);
  const auto output = dst.download();
  for (int p = 0; p < 2 * group; ++p)
    for (int c = 0; c < head_dim; ++c) {
      auto idx = [=](int r) { return (p * rows + r) * head_dim + c; };
      float peak = 0.f;
      for (int r = keep; r < rows; ++r) peak = std::max(peak, std::abs(float(input[idx(r)])));
      const float limit = storage == Storage::fp8 ? 448.f : 127.f;
      const float scale = std::max(peak / limit, 1.e-8f);
      for (int r = 0; r < rows; ++r) {
        float expected = float(input[idx(r)]);
        if (r >= keep && storage != Storage::bf16) {
          const float code = expected / scale;
          expected = scale * (storage == Storage::fp8 ? float(__nv_fp8_e4m3(code)) : std::nearbyint(code));
        }
        require(float(output[idx(r)]) == float(Bf(expected)), "KV round trip");
      }
    }
}

void collect() {
  constexpr int group = 2, rows = 5, stride = 3 * group * head_dim, width = group * head_dim;
  const auto qkv = pattern(rows * stride, 23);
  const std::vector<int> index = {-1, 2, 0, -1, 1};
  std::vector<Bf> rotation(rows * 192, Bf(0.f));
  for (int i = 0; i < rows * 192; i += 4) rotation[i] = rotation[i + 3] = Bf(1.f);
  KvShape shape{1, 2, group};
  DeviceBuf<Bf> in(qkv), prefix(shape.elements()), rope(rotation), norm(std::vector<Bf>(head_dim, Bf(0.75f)));
  DeviceBuf<int> map(index);
  prefix.poison_nan();
  collect_kv(prefix.ptr, in.ptr + stride + width, in.ptr + stride + 2 * width, norm.ptr, rope.ptr, map.ptr,
             1, rows - 1, stride, shape, nullptr);
  prepare_audio(in.ptr, rows, group, norm.ptr, norm.ptr, rope.ptr, nullptr);
  const auto saved = prefix.download(), updated = in.download();
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < group * 3; ++h) {
      const int base = r * stride + h * head_dim;
      double ss = 0;
      for (int c = 0; c < head_dim; ++c) ss += std::pow(float(qkv[base + c]), 2);
      for (int c = 0; c < head_dim; ++c) {
        const double value = float(qkv[base + c]);
        const double expected = h < group * 2 ? 0.75 * value / std::sqrt(ss / head_dim + eps) : value;
        close_bf(updated[base + c], expected);
        if (index[r] >= 0 && h >= group) close_bf(saved[((h - group) * 3 + index[r]) * head_dim + c], expected);
      }
    }
}

void cached_attention() {
  constexpr int group = 2, width = group * head_dim, rows = 3, prefix_rows = 5, stride = heads * head_dim;
  Cache cache;
  cache.shape = {1, prefix_rows - 1, group, Storage::bf16};
  cache.audio.rows = rows;
  std::vector<Bf> prefix(cache.shape.elements(), Bf(0.f)), input(rows * width * 3, Bf(0.f));
  for (int h = 0; h < group; ++h) {
    for (int i = 0; i < prefix_rows; ++i)
      std::fill_n(prefix.data() + ((group + h) * prefix_rows + i) * head_dim, head_dim, Bf(float(i + h)));
    for (int i = 0; i < rows; ++i)
      std::fill_n(input.data() + (3 * i + 2) * width + h * head_dim, head_dim, Bf(float(i + h + prefix_rows)));
  }
  DeviceBuf<Bf> p(prefix), qkv(input), rope(rows * 192), out(rows * width);
  DeviceBuf<Bf> attn(rows * stride), norm(std::vector<Bf>(head_dim, Bf(1.f)));
  DeviceBuf<std::byte> packed(cache.shape.bytes());
  attn.zero();
  rope.zero();
  cache.prefix = p.ptr;
  cache.qkv = qkv.ptr;
  cache.rope = rope.ptr;
  cache.out = out.ptr;
  cache.data = packed.ptr;
  Block block{};
  block.q_norm = block.k_norm = norm.ptr;
  cache.finish(0, 0, false, block, attn.ptr, nullptr);
  p.poison_nan();
  cache.finish(0, 0, true, block, attn.ptr, nullptr);
  const auto got = attn.download();
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < stride; ++j)
      close_bf(got[r * stride + j], j < width ? 3.5 + j / head_dim : 0.);
}

void audio_solver() {
  constexpr int frames = 5, rows = frames * audio_streams, n = rows * audio_in;
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) v[i] = float(i % 23 - 11) / 8.f;
  DeviceBuf<float> x(n), prev(n), velocity(v);
  x.zero();
  prev.poison_nan();
  integrate_audio(x.ptr, velocity.ptr, frames, 0.125f, prev.ptr, 0.f, nullptr);
  auto first = x.download();
  auto next = v;
  for (float& value : next) value += 0.5f;
  velocity.upload(next);
  integrate_audio(x.ptr, velocity.ptr, frames, 0.0625f, prev.ptr, 0.25f, nullptr);
  auto second = x.download();
  for (int i = 0; i < n; ++i) {
    const int j = (i % rows) * audio_in + i / rows;
    require(first[i] == 0.125f * v[j], "Euler update");
    require(second[i] == first[i] + 0.0625f * (1.25f * next[j] - 0.25f * v[j]), "variable AB2 update");
  }
}

// Exercise the loader and both passes without depending on a local checkpoint.
void make_adapter(const std::filesystem::path& path) {
  constexpr int rank = 16, inner = heads * head_dim;
  std::ofstream(path.parent_path() / "looped_h3_config.json")
      << R"({"max_loops":2,"core_start":1,"core_end":3,"ram_rank":16,"audio_ram_rank":16,)"
      << R"("lora_rank":16,"recur_lora_rank":16})";
  std::vector<std::vector<float>> values;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add = [&](std::string name, std::vector<std::int64_t> shape, float value = 0.f) {
    auto& v = values.emplace_back(std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>()), value);
    if (value == 0.f)
      for (int i = 0; i < int(v.size()); ++i) v[i] = float((i * 13 + i / 11) % 31 - 15) * 0.00025f;
    tensors.emplace_back(name, TensorView{Dtype::f32, shape, reinterpret_cast<const std::byte*>(v.data()),
                                          v.size() * sizeof(float)});
  };
  for (const char* key : {"lora_pass_scale", "recur_pass_scale", "audio_out_alpha", "xsa_gate_logits"})
    add(key, {2}, 0.7f);
  add("loop_out_alpha", {2, hidden}, 0.65f);
  add("reentry_mix_logits", {2}, -0.5f);
  for (int block : {1, 2}) {
    for (const char* prefix : {"ram_blocks", "audio_ram_blocks"}) {
      const auto stem = std::format("{}.{}.", prefix, block);
      add(stem + "down.weight", {rank, hidden});
      add(stem + "loop_bias", {2, rank}, 0.25f);
      add(stem + "up.weight", {2 * hidden, rank});
    }
    constexpr std::string_view names[] = {"to_q", "to_k", "to_v", "to_out", "ff_proj", "ff_out"};
    constexpr int in[] = {hidden, hidden, hidden, inner, hidden, ffn};
    constexpr int out[] = {inner, inner, inner, hidden, 2 * ffn, hidden};
    for (bool recur : {false, true}) {
      for (int i = 0; i < (recur ? 4 : 6); ++i) {
        const auto stem = std::format("{}_lora.branches.b{}_{}", recur ? "recur" : "core", block, names[i]);
        add(stem + ".lora_a.weight", {rank, in[i]});
        add(stem + ".lora_b.weight", {out[i], rank});
      }
    }
  }
  write_safetensors(path, tensors);
  tensors.clear();
  values.clear();
  for (int block : {0, 1, 2, 3, 4, 5}) {
    const auto stem = std::format("transformer_blocks.{}.attn.to_q.", block);
    add(stem + "lora_A.weight", {rank, hidden});
    add(stem + "lora_B.weight", {inner, rank});
  }
  write_safetensors(path.parent_path() / "ref.safetensors", tensors);
}

constexpr plan::Settings k_attention{.qkv_chunk = 16, .cuda_graph = plan::CudaGraph::off};

Result sample(Model& model, const Request& request, cudaStream_t stream) {
  model::prepare(model, request, k_attention, 0, stream);
  return model::render(model, request, k_attention, stream);
}

void same_output(const Result& a, const Result& b) {
  require(a.video == b.video && a.audio == b.audio && a.audio_state == b.audio_state,
          "Looped output changed after switching execution modes");
}

void ab2_tail(Model& model, Request request, const Result& main, cudaStream_t stream) {
  LoopedSettings settings;
  settings.tail = TailMode::carry_step1;
  settings.ab2 = true;
  settings.tail_steps = 4;
  Run tail;
  prepare_tail(request, tail, settings, main);
  tail.cache.layout_for(request.layout);
  struct Oracle {
    Model& model;
    const std::vector<float>& sigmas;
    std::vector<double> x;
    std::vector<float> prev;
    int steps = 0;
  } oracle{model, request.sigmas, {request.audio.begin(), request.audio.end()}, {}};
  Progress progress{.ctx = &oracle};
  progress.on_step_x0 = [](void* ctx, int step, int, const float*, bool, int, int, int, double, cudaStream_t st) {
    auto& ref = *static_cast<Oracle*>(ctx);
    require(step == ref.steps++, "missing tail evaluation");
    const auto v = test_gpu::download_vec<float>(ref.model.buffers.head_rows, ref.x.size(), st);
    const int rows = int(v.size()) / audio_in;
    const auto& s = ref.sigmas;
    const double dt = double(s[step]) - s[step + 1];
    const double ratio = step ? dt / (2. * (double(s[step - 1]) - s[step])) : 0.;
    for (int i = 0; i < int(v.size()); ++i) {
      const int j = (i % rows) * audio_in + i / rows;
      const double u = v[j];
      ref.x[i] += dt * (step ? u + ratio * (u - ref.prev[j]) : u);
    }
    ref.prev = v;
  };
  model.progress = &progress;
  ScopeGuard reset{[&] { model.progress = nullptr; }};
  const auto result = sample(model, request, stream);
  require(result.video == main.video && oracle.steps == settings.tail_steps && result.audio.size() == oracle.x.size(),
          "tail changed the video or skipped an AB2 interval");
  for (std::size_t i = 0; i < result.audio.size(); ++i)
    require(std::abs(result.audio[i] - oracle.x[i]) < 2.e-6 * std::max(1., std::abs(oracle.x[i])), "AB2 trajectory");
}

void interrupt(Model& model, const Request& request, bool cancel, cudaStream_t stream) {
  std::atomic<bool> flag{cancel};
  Progress progress{.ctx = &flag};
  progress.on_block = [](void* ctx, int, int, int block, int, cudaStream_t) {
    if (block != 5) return;
    throw_if_cancelled(static_cast<std::atomic<bool>*>(ctx));
    throw std::logic_error("injected failure");
  };
  model.progress = &progress;
  ScopeGuard reset{[&] { model.progress = nullptr; }};
  auto error = check::error_of([&] { (void)model::render(model, request, k_attention, stream); });
  require(error == (cancel ? "cancelled" : "injected failure"), "lost render exception");
  gpu::sync_setup(stream);
}

// Use the planner's actual minimum and account for process/device reserves.
PlanFit set_budget(Model& model, const Request& request, std::size_t desired) {
  model.vram_budget = desired + (1ull << 30);
  for (int i = 0; i < 5; ++i) {
    const auto fit = plan_fit(model, request, k_attention);
    if (fit.budget_bytes == desired) return fit;
    model.vram_budget = model.vram_budget - fit.budget_bytes + desired;
  }
  throw std::runtime_error("cannot establish synthetic Looped budget");
}

std::size_t device_owned() {
  const auto limit = tela::cuda::memory_ledger().inspect({admission::ResourceKind::device, 0});
  return limit ? limit->account.owned_bytes : 0;
}

void lifecycle() {
  const auto facts = gpu::read(0);
  auto stream = gpu::Stream::create(false);
  const auto pins = Pinned::total_pinned_bytes(), device = device_owned();
  check::TempDir dir{"tela_looped_"};
  LoopedSettings settings;
  settings.adapter = dir.path() / "looped.safetensors";
  settings.loops = 2;
  settings.alpha_mult = 1.25f;
  make_adapter(settings.adapter);
  Request request = test_h3::make_request({1.f, 0.f}, {});
  request.control_latent.clear();
  Run run;
  run.open(settings);
  run.split = true;
  run.carry = false;
  Result reference;
  {
    auto fixture = std::make_unique<test_h3::SyntheticDit>();
    fixture->build(facts, linear::Format::int8, false, stream);
    auto& model = fixture->model;
    model.plan = plan::open(k_attention);
    const auto plain_request = request;
    const auto plain = sample(model, plain_request, stream);
    request.loop = &run;
    reference = sample(model, request, stream);
    require(plain.video != reference.video && model.resident_blocks == block_count, "inactive Looped fixture");
    const auto alpha = test_gpu::download_vec<float>(run.alpha, hidden, stream);
    // Runtime tanhf and constant folding can round one float ULP apart.
    const auto gate_matches = [&](float gate, float logit) {
      return std::abs(gate - std::tanh(double(logit)) * settings.alpha_mult) < 2.e-7;
    };
    require(gate_matches(alpha[0], 0.65f) && gate_matches(run.audio_alpha[0], 0.7f), "adapter gate scaling");
    request.loop = nullptr;
    same_output(plain, sample(model, request, stream));
    request.loop = &run;
    same_output(reference, sample(model, request, stream));
    const auto capacity = model.arena.capacity();
    const auto* arena = model.arena.at(0);
    model.vram_budget = 1;
    require(!check::error_of([&] { model::prepare(model, request, k_attention, 0, stream); }).empty() &&
            model.arena.capacity() == capacity && model.arena.at(0) == arena, "failed admission replaced live arena");
    model.vram_budget = 0;
    same_output(reference, model::render(model, request, k_attention, stream));

    auto guided = request;
    using layout::Kind;
    const layout::Segment parts[] = {{0, 8, Kind::text}, {8, 12, Kind::ref_img, 1, 2, 2},
                                     {12, 16, Kind::audio}, {16, 24, Kind::video, 2, 2, 2}};
    guided.layout = layout::regroup(parts, std::vector<double>(24 * 3), std::vector<std::uint8_t>(8));
    guided.cond_video.resize(4 * video_in, 0.1f);
    model.ref_lora = RefLora::open(dir.path() / "ref.safetensors", {block_count, hidden, ffn, heads, head_dim});
    const auto with_ref = sample(model, guided, stream);
    for (bool cancel : {true, false}) {
      interrupt(model, guided, cancel, stream);
      same_output(plain, sample(model, plain_request, stream));
      same_output(with_ref, sample(model, guided, stream));
    }
    model.ref_lora.reset();
    auto full = request;
    full.sigmas = shifted_schedule(4, shift_video);
    run.carry = true;
    const auto main = sample(model, full, stream);
    ab2_tail(model, full, main, stream);
    run.carry = false;
    // At 20 rows all head-group counts can have the same peak. Make attention dominate the workspace.
    request = test_h3::make_request({1.f, 0.f}, {}, 128);
    request.control_latent.clear();
    request.loop = &run;
    reference = sample(model, request, stream);
    plan::close(model.plan);
    if (model.heap.is_fallback()) throw check::Skip{"streamed Looped requires CUDA VMM"};
  }
  {
    auto fixture = std::make_unique<test_h3::SyntheticDit>();
    fixture->build(facts, linear::Format::int8, true, stream);
    auto& model = fixture->model;
    model.plan = plan::open(k_attention);
    model.vram_budget = 1;
    const auto minimum = plan_fit(model, request, k_attention);
    const auto mapped = model.heap.mapped();
    const auto error = check::error_of([&] { model::prepare(model, request, k_attention, 0, stream); });
    require(!minimum.fits && error.find(std::to_string(minimum.peak_bytes)) != std::string::npos &&
            model.arena.capacity() == 0 && model.heap.mapped() == mapped, "late rejection of undersized VRAM");
    set_budget(model, request, minimum.peak_bytes);
    same_output(reference, sample(model, request, stream));
    require(model.resident_blocks == 0 && model.buffers.ring_mode == RingMode::linear_2slot &&
            model.buffers.head_groups > 1, "minimum budget must exercise grouped linear streaming");
    interrupt(model, request, true, stream);
    // A larger budget may buy a faster ring before it buys resident blocks.
    for (int i = 1; i < block_count; ++i) {
      const auto extra = model.weights.block_offset[i] - model.weights.non_block_bytes;
      const auto fit = set_budget(model, request, minimum.peak_bytes + extra);
      if (fit.resident_bytes > 0 || fit.all_resident) break;
    }
    same_output(reference, sample(model, request, stream));
    require(model.resident_blocks > 0 && model.resident_blocks < block_count, "missing partial residency");
    plan::close(model.plan);
  }
  require(tela::cuda::memory_ledger().snapshot().healthy && device_owned() == device &&
          Pinned::total_pinned_bytes() == pins, "Looped leaked device memory or pinned host buffers");
}

}

int main(int argc, char** argv) {
  const bool fast = argc == 2 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("h3_looped_kernels", [fast] {
    recurrence();
    ram_projection(16);
    ram_projection(32);
    gated_attention(3 * head_dim, 9 * head_dim);
    gated_attention(6 * head_dim, 3 * head_dim);
    kv(Storage::bf16);
    kv(Storage::int8);
    kv(Storage::fp8);
    collect();
    cached_attention();
    audio_solver();
    if (!fast) lifecycle();
  });
}
