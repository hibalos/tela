#include "models/h3/looped.h"

#include "core/check.h"
#include "core/pinned_uploader.h"
#include "models/h3/options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <format>
#include <stdexcept>

namespace tela::model::looped {
namespace {

constexpr int k_inner = heads * head_dim;
constexpr int k_chunk = 1024;

struct Reader {
  const Safetensors& file;
  Bump& mem;
  PinnedUploader* uploader;
  cudaStream_t stream;
  std::size_t count = 0;

  std::vector<float> vector(std::string_view key, int rows) {
    expect_float(file, key, {rows});
    ++count;
    return read_as<float>(file, key);
  }

  template<class T = Bf>
  const T* tensor(std::string_view key, std::initializer_list<std::int64_t> shape, bool swap = false) {
    const TensorView& view = expect_float(file, key, shape);
    ++count;
    const std::size_t n = view.bytes / (view.dtype == Dtype::f32 ? 4 : 2);
    T* dst = mem.alloc<T>(n);
    if (!dst) return reinterpret_cast<const T*>(view.data);
    auto data = read_as<T>(file, key);
    if (swap) std::rotate(data.begin(), data.begin() + std::ptrdiff_t(n / 2), data.end());
    uploader->upload(dst, data.data(), n * sizeof(T), stream);
    return dst;
  }

  lora::Factors pair(const std::string& stem, int slot, int rank, bool upper, int offset = 0) {
    constexpr int inputs[] = {hidden, k_inner, hidden, ffn};
    constexpr int outputs[] = {k_inner, hidden, 2 * ffn, hidden};
    const Bf* a = tensor(stem + (upper ? ".lora_A.weight" : ".lora_a.weight"), {rank, inputs[slot]});
    const Bf* b = tensor(stem + (upper ? ".lora_B.weight" : ".lora_b.weight"), {outputs[slot], rank}, slot == 2);
    return lora::Factors::make_lora(a, b, rank, outputs[slot], 1.f, 1.f, 1.f, offset);
  }

  Ram ram(const std::string& stem, int rank, int n) {
    return {tensor(stem + "down.weight", {rank, hidden}), tensor(stem + "loop_bias", {n, rank}),
            tensor(stem + "up.weight", {2 * hidden, rank}), rank};
  }

  void finish() const {
    if (count != file.names().size()) throw std::runtime_error("unexpected adapter tensors in " + file.path().string());
  }
};

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

void load_pi(Run& run, Reader reader) {
  const auto& file = reader.file;
  run.head.video_w = reader.tensor("proj_out.weight", {video_in, hidden});
  run.head.audio_w = reader.tensor("audio_proj_out.weight", {audio_in, hidden});
  run.head.video_b = reader.tensor<float>("proj_out.bias", {video_in});
  run.head.audio_b = reader.tensor<float>("audio_proj_out.bias", {audio_in});
  run.norm = reader.tensor("norm_out.norm.weight", {hidden});
  run.io.head_adaln = reader.tensor("norm_out.linear.weight", {2 * hidden, curve_dim});
  run.io.head_adaln_bias = reader.tensor<float>(
      file.has("norm_out.folded_bias") ? "norm_out.folded_bias" : "norm_out.linear.bias", {2 * hidden});
  constexpr std::string_view names[] = {"attn.to_out.0", "ff.net.0.proj", "ff.net.2"};
  for (int i = 0; i < block_count; ++i) {
    const auto prefix = std::format("transformer_blocks.{}.", i);
    Adapter& layer = run.aligned[i];
    layer.adaln = reader.tensor(prefix + "adaln_proj.linear.weight", {6 * modalities * hidden, curve_dim});
    for (int j = 1; j <= 3; ++j)
      layer.branch[j] = {reader.pair(prefix + std::string(names[j - 1]), j, 64, true)};
  }
  reader.finish();
}

void load_core(Run& run, Reader reader) {
  const auto& opt = *run.settings;
  std::ifstream input(reader.file.config_dir() / "looped_h3_config.json");
  if (!input) throw std::runtime_error("missing looped_h3_config.json beside adapter");
  const auto cfg = nlohmann::json::parse(input);
  const int n = cfg.value("max_loops", 4);
  run.start = cfg.value("core_start", 22);
  run.end = cfg.value("core_end", 38);
  run.loops = opt.loops;
  run.eta = cfg.value("ram_eta", 0.5f);
  run.gated = opt.xsa && cfg.value("enable_gated_xsa", true);
  if (cfg.value("num_blocks", block_count) != block_count || cfg.value("d_model", hidden) != hidden ||
      n < run.loops || n > 4 || !std::isfinite(run.eta))
    throw std::runtime_error("incompatible recurrent depth, width or RAM scale");
  run.order = visits(run.start, run.end, run.loops);
  const auto rank = [&](const char* key, int fallback) {
    const int r = cfg.value(key, fallback);
    if (r < 1 || r > hidden) throw std::runtime_error(std::string("invalid ") + key);
    return r;
  };
  const int shared = rank("ram_rank", 32), audio = rank("audio_ram_rank", 16);
  run.max_rank = std::max(shared, audio);
  const int ranks[] = {rank("lora_rank", 16), rank("recur_lora_rank", 8)};
  const float scales[] = {cfg.value("lora_alpha", 16.f) / ranks[0], cfg.value("recur_lora_alpha", 8.f) / ranks[1]};
  const std::vector<float> strengths[] = {reader.vector("lora_pass_scale", n), reader.vector("recur_pass_scale", n)};
  run.mix = reader.vector("reentry_mix_logits", n);
  for (float& v : run.mix) v = sigmoid(v);
  run.audio_alpha = reader.vector("audio_out_alpha", n);
  scale_alpha(run.audio_alpha, opt.alpha_mult);
  const auto gates = reader.vector("xsa_gate_logits", run.end - run.start);
  expect_float(reader.file, "loop_out_alpha", {n, hidden});
  ++reader.count;
  auto* alpha = reader.mem.alloc<float>(std::size_t(n) * hidden);
  if (alpha) {
    auto data = read_as<float>(reader.file, "loop_out_alpha");
    scale_alpha(data, opt.alpha_mult);
    reader.uploader->upload(alpha, data.data(), data.size() * sizeof(float), reader.stream);
  }
  run.alpha = alpha;
  constexpr std::string_view names[] = {"to_q", "to_k", "to_v", "to_out", "ff_proj", "ff_out"};
  for (int i = run.start; i < run.end; ++i) {
    auto& block = run.core[i];
    block.shared = reader.ram(std::format("ram_blocks.{}.", i), shared, n);
    block.audio = reader.ram(std::format("audio_ram_blocks.{}.", i), audio, n);
    block.gate = run.gated ? sigmoid(gates[i - run.start]) : 0.f;
    for (auto& pass : block.passes)
      for (auto& branch : pass.branch) branch.clear();
    for (int p = 0; p < 6; ++p) {
      const int slot = std::max(0, p - 2);
      for (int kind = 0; kind < (p < 4 ? 2 : 1); ++kind) {
        const auto name = std::format("{}_lora.branches.b{}_{}", kind ? "recur" : "core", i, names[p]);
        auto factor = reader.pair(name, slot, ranks[kind], false, slot == 0 ? p * k_inner : 0);
        for (int r = kind; r < run.loops; ++r) {
          factor.strength = strengths[kind][r] * opt.lora_scale;
          factor.alpha_scale = scales[kind];
          factor.scale = factor.strength * factor.alpha_scale;
          if (factor.scale != 0.f) block.passes[r].branch[slot].push_back(factor);
        }
      }
    }
  }
  reader.finish();
}

bool audio_kind(layout::Kind kind) {
  return kind == layout::Kind::audio || kind == layout::Kind::ref_audio || kind == layout::Kind::cond_audio;
}

}

void scale_alpha(std::span<float> values, float multiplier) {
  for (float& v : values) v = std::tanh(v) * multiplier;
}

std::vector<Visit> visits(int start, int end, int loops) {
  if (start < 0 || end > block_count || end <= start || loops < 1 || loops > 4)
    throw std::invalid_argument("invalid core interval or loop count");
  std::vector<Visit> result;
  result.reserve(block_count + (loops - 1) * (end - start));
  for (int i = 0; i < start; ++i) result.push_back({i, -1});
  for (int r = 0; r < loops; ++r)
    for (int i = start; i < end; ++i) result.push_back({i, r});
  for (int i = end; i < block_count; ++i) result.push_back({i, -1});
  return result;
}

Pieces expand(const Pieces& base, std::span<const Visit> order, int resident, int stride) {
  if (resident < 0 || resident > block_count || (stride != 1 && stride != 4) ||
      base.copies.size() != std::size_t(block_count - resident) * stride)
    throw std::invalid_argument("invalid streamed weight layout");
  Pieces result;
  result.slot_bytes = base.slot_bytes;
  result.copies.reserve(order.size() * stride);
  for (const auto& visit : order) {
    if (visit.block < resident) continue;
    for (int j = 0; j < stride; ++j)
      result.copies.push_back(base.copies.at(std::size_t(visit.block - resident) * stride + j));
  }
  return result;
}

void Run::open(const LoopedSettings& options) {
  settings = &options;
  carry = options.tail_mode() == TailMode::carry_step1;
  pi = !options.pih3.empty();
  if (options.recurrent()) {
    adapter_file.emplace(options.adapter);
    core.resize(block_count);
  }
  if (pi) {
    pi_file.emplace(options.pih3);
    aligned.resize(block_count);
  }
  Bump mem = Bump::measure();
  weights(mem, nullptr, nullptr);
  weight_bytes = mem.bytes();
}

void Run::weights(Bump& mem, PinnedUploader* uploader, cudaStream_t stream) {
  if (adapter_file) load_core(*this, {*adapter_file, mem, uploader, stream});
  if (pi_file) load_pi(*this, {*pi_file, mem, uploader, stream});
}

void Run::workspace(Bump& mem, std::size_t rows, std::size_t audio_floats, int groups) {
  if (loops > 1) {
    const History next{mem.alloc<Bf>(rows * hidden), mem.alloc<Bf>(rows * hidden),
                       mem.alloc<Bf>(rows * hidden), mem.alloc<Bf>(rows * hidden)};
    if (mem.base) history = next;
    if (auto* p = mem.alloc<std::uint8_t>(rows)) kinds = p;
    if (auto* p = mem.alloc<Bf>(std::size_t(k_chunk) * (2 * hidden + max_rank))) ram_scratch = p;
  }
  if (carry || ab2) {
    if (auto* p = mem.alloc<float>(audio_floats)) audio_state = p;
  }
  if (cache.enabled()) cache.allocate(mem, groups);
}

std::size_t Run::bytes(std::size_t rows, std::size_t audio_floats, int groups) {
  Bump mem = Bump::measure();
  mem.alloc(weight_bytes);
  workspace(mem, rows, audio_floats, groups);
  return mem.bytes();
}

void Run::bind(Model& model, const Request& request, cudaStream_t stream) {
  if (pi && model.weights.curve_dim != curve_dim)
    throw std::runtime_error("aligned pi-H3 requires a pruned plain H3 head with rank-8 AdaLN");
  pieces = {};
  auto& b = model.buffers;
  const auto size = bytes(request.layout.rows, request.audio.size(), b.head_groups);
  if (size == 0) return;
  auto mem = Bump::over(b.loop_storage, size);
  PinnedUploader uploader("adapter_stage", 4u << 20);
  if (weight_bytes) {
    for (const auto& block : model.weights.blocks)
      for (int j = 0; j < 4; ++j)
        if (!block.branch[j].empty()) merged[j].reserve(block.branch[j].size() + (j == 0 ? 6 : 2));
    weights(mem, &uploader, stream);
    if (mem.bytes() != weight_bytes) throw std::runtime_error("adapter size changed during setup");
  }
  workspace(mem, request.layout.rows, request.audio.size(), b.head_groups);
  if (cache.enabled())
    uploader.upload(cache.index, cache.indices.data(), cache.indices.size() * sizeof(int), stream);
  if (loops > 1) {
    std::vector<std::uint8_t> tags(request.layout.rows);
    for (const auto& s : request.layout.segments) {
      const bool image = s.kind == layout::Kind::video || s.kind == layout::Kind::ref_img || s.kind == layout::Kind::cond;
      std::fill_n(tags.begin() + request.layout.engine_row[s.begin], s.end - s.begin, audio_kind(s.kind) ? 2 : int(image));
    }
    uploader.upload(kinds, tags.data(), tags.size(), stream);
  }
  if (loops > 0 && model.resident_blocks < block_count)
    pieces = expand(model.stream_pieces, order, model.resident_blocks, b.ring_mode == RingMode::linear_2slot ? 4 : 1);
}

const Adapter* Run::overlay(int block, int pass, bool use_pi) const noexcept {
  if (use_pi) return &aligned[block];
  return pass >= 0 ? &core[block].passes[pass] : nullptr;
}

void Run::attach(Block& block, const Adapter* adapter, int slot) {
  if (!adapter) return;
  if (slot == 0 && adapter->adaln) block.adaln = adapter->adaln;
  const auto& extra = adapter->branch[slot];
  if (extra.empty()) return;
  auto& branch = block.branch[slot];
  if (branch.empty()) {
    branch = extra;
    return;
  }
  auto& dst = merged[slot];
  dst.assign(branch.begin(), branch.end());
  dst.insert(dst.end(), extra.begin(), extra.end());
  branch = dst;
}

void Run::begin(Visit visit, Bf* h, const layout::Layout& layout, cudaStream_t stream) const {
  if (visit.pass < 0 || loops < 2) return;
  const auto& layer = core[visit.block];
  if (visit.block == start) {
    if (visit.pass == 0) {
      CUDA_CHECK(cudaMemcpyAsync(history.entry, h, std::size_t(layout.rows) * hidden * sizeof(Bf),
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      reenter(history, h, layout.rows, hidden, mix[visit.pass], visit.pass == 1, stream);
    }
  }
  if (visit.pass == 0) return;
  modulate(h, history.delta, layout.rows, hidden, layer.shared, visit.pass, eta, ram_scratch, k_chunk, stream);
  for (const auto& s : layout.segments) {
    if (!audio_kind(s.kind)) continue;
    const auto offset = std::size_t(layout.engine_row[s.begin]) * hidden;
    modulate(h + offset, history.delta + offset, s.end - s.begin, hidden, layer.audio, visit.pass, eta,
             ram_scratch, k_chunk, stream);
  }
}

void Run::finish(Visit visit, Bf* h, int rows, cudaStream_t stream) const {
  if (visit.pass > 0 && visit.block + 1 == end)
    write_back(h, history, rows, hidden, alpha + std::size_t(visit.pass) * hidden, audio_alpha[visit.pass], kinds, stream);
}

}
