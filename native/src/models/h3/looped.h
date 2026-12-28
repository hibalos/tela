#pragma once

#include "core/bump.h"
#include "kernels/attn/chunked.h"
#include "models/h3/dit.h"
#include "models/h3/kernels/looped.h"

namespace tela::model {

struct LoopedSettings;
enum class TailKv;

namespace looped {

void scale_alpha(std::span<float> values, float multiplier);

struct Visit { int block, pass; };
std::vector<Visit> visits(int start, int end, int loops);
Pieces expand(const Pieces& base, std::span<const Visit> order, int resident, int stride);

struct Adapter {
  std::array<std::vector<lora::Factors>, 4> branch;
  const Bf* adaln = nullptr;
};

struct Recurrence {
  Ram shared, audio;
  float gate = 0.f;
  std::array<Adapter, 4> passes;
};

struct Cache {
  layout::Layout audio;
  std::vector<int> indices;
  KvShape shape{};
  bool offload = false;
  std::unique_ptr<Pinned> host;
  std::byte* data = nullptr;
  Bf *prefix = nullptr, *qkv = nullptr, *out = nullptr, *rope = nullptr;
  int* index = nullptr;
  bool enabled() const noexcept { return shape.video > 0; }
  void layout_for(const layout::Layout& layout);
  void allocate(Bump& mem, int groups);
  void finish(int block, int group, bool replay, const Block& weights, Bf* attn, cudaStream_t stream) const;
};

struct Run {
  int start = 0, end = 0, loops = 0, max_rank = 0;
  float eta = 0.f;
  bool split = false;
  bool pi = false, gated = false, carry = false, tail = false, ab2 = false;
  std::vector<Visit> order;
  Pieces pieces;
  std::vector<Recurrence> core;
  std::vector<Adapter> aligned;
  std::array<std::vector<lora::Factors>, 4> merged;
  StepHead head;
  HeadIoWeights io;
  const Bf* norm = nullptr;
  std::vector<float> mix, audio_alpha;
  const float* alpha = nullptr;
  History history;
  std::uint8_t* kinds = nullptr;
  Bf *values = nullptr, *ram_scratch = nullptr;
  float* audio_state = nullptr;
  std::size_t weight_bytes = 0;
  std::optional<Safetensors> adapter_file, pi_file;
  Cache cache;
  std::vector<Modulation> mods;
  const LoopedSettings* settings = nullptr;

  void open(const LoopedSettings& options);
  void bind(Model& model, const Request& request, cudaStream_t stream);
  std::size_t bytes(std::size_t rows, std::size_t audio_floats, int groups);
  bool uses_pi(int step) const noexcept { return pi && step >= 2 && step < 4; }
  const Adapter* overlay(int block, int pass, bool use_pi) const noexcept;
  void attach(Block& block, const Adapter* adapter, int slot);
  void begin(Visit visit, Bf* h, const layout::Layout& layout, cudaStream_t stream) const;
  void finish(Visit visit, Bf* h, int rows, cudaStream_t stream) const;

 private:
  void weights(Bump& mem, PinnedUploader* uploader, cudaStream_t stream);
  void workspace(Bump& mem, std::size_t rows, std::size_t audio_floats, int groups);
};

struct Pass {
  Run* run = nullptr;
  const Adapter* adapter = nullptr;
  float gate = 0.f;
  bool replay = false;
  bool cached() const noexcept { return run && run->cache.enabled(); }
  void consume(const attn::chunked::QkvChunkView& qkv, int row, int count, int group_heads,
               const Block& block, const Bf* rope, cudaStream_t stream) const;
};

std::vector<float> tail_sigmas(bool fresh, int steps);
std::pair<int, int> proxy_size(int h, int w, int edge);
bool fits_host(std::size_t bytes, const os::HostCapacity& cap, std::size_t pinned);
struct PlanFit {
  std::size_t budget_bytes, peak_bytes, resident_bytes;
  bool fits, all_resident;
  bool accepts_cache(bool automatic) const noexcept;
  void require_fit(std::string_view stage) const;
};
PlanFit plan_fit(const Model& model, const Request& request, const plan::Settings& attention);
int proxy_edge(std::size_t budget_bytes) noexcept;
std::vector<int> proxy_edges(std::size_t budget_bytes, int requested);
void prepare_tail(Request& request, Run& run, const LoopedSettings& settings, const Result& result);
}
}
