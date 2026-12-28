#include "common/h3_dit.h"

namespace {

using namespace test_h3;

constexpr int k_cn_blocks = 4;
constexpr std::array<int, k_cn_blocks> k_cn_layers{0, 12, 25, 37};

std::unique_ptr<ControlNet> make_synthetic_controlnet(linear::Format fmt, cudaStream_t stream) {
  auto net = std::make_unique<ControlNet>();
  net->format = fmt;
  net->header.blocks = k_cn_blocks;
  net->header.in_channels = latent_channels;
  net->header.injection_layers.assign(k_cn_layers.begin(), k_cn_layers.end());
  net->block_at_layer.fill(-1);

  std::uint32_t s = 91011u;
  net->before_proj = alloc_linear_heap(net->heap, linear::Format::bf16, hidden, hidden, 701u, stream);
  net->before_bias = alloc_heap_vals<float>(net->heap, hidden, s, 0.01f, 0.0f, stream);
  net->proj_in = alloc_heap_vals<__nv_bfloat16>(net->heap, std::size_t(hidden) * video_in, s, 0.005f, 0.0f, stream);
  net->proj_in_bias = alloc_heap_vals<float>(net->heap, hidden, s, 0.01f, 0.0f, stream);
  net->heap.align_granularity();
  net->non_block_bytes = net->heap.used();

  net->blocks.reserve(k_cn_blocks);
  net->block_offset.reserve(k_cn_blocks);
  net->block_bytes.reserve(k_cn_blocks);
  for (int i = 0; i < k_cn_blocks; ++i) {
    net->heap.align_granularity();
    const std::size_t start = net->heap.used();
    ControlBlock cb{};
    cb.inject_layer = k_cn_layers[std::size_t(i)];
    cb.base = alloc_block_heap(net->heap, fmt, 2000u + std::uint32_t(i) * 97u, stream);
    cb.after_proj = alloc_linear_heap(net->heap, linear::Format::bf16, hidden, hidden, 3000u + std::uint32_t(i) * 53u, stream);
    cb.after_bias = alloc_heap_vals<float>(net->heap, hidden, s, 0.01f, 0.0f, stream);
    net->blocks.push_back(cb);
    net->block_offset.push_back(start);
    net->block_bytes.push_back(net->heap.used() - start);
    net->block_at_layer[std::size_t(cb.inject_layer)] = i;
  }
  net->heap.align_granularity();
  net->resident_blocks = k_cn_blocks;
  net->ring_slots = 0;
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return net;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size() && !a.empty(), "result size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output value");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

void force_control_residency(Model& model, const Request& req, const plan::Settings& attn, int target_resident,
                             cudaStream_t stream) {
  ControlNet& net = *model.controlnet;
  const std::vector<std::size_t> spans = controlnet::block_vmm_spans(net);
  std::size_t max_payload = 0;
  for (std::size_t b : net.block_bytes) max_payload = std::max(max_payload, b);
  const std::size_t slot_bytes = round_up(max_payload, std::size_t(256));
  const int streamed = net.header.blocks - target_resident;
  const int ring_slots = streamed > 0 ? std::min(2, streamed) : 0;
  const std::size_t ring_bytes = std::size_t(ring_slots) * slot_bytes;
  std::size_t keep_bytes = net.non_block_bytes;
  for (int i = 0; i < target_resident; ++i) keep_bytes += spans[std::size_t(i)];

  model::prepare(model, req, attn, 0, stream);
  const ControlRingPlan plan{target_resident, ring_slots, keep_bytes, slot_bytes, ring_bytes};
  if (ring_bytes > 0) {
    const std::size_t floor_pad = vram::steady_floor_bytes(model.profile.facts.is_wddm, model.profile.facts.vram);
    const std::size_t base_vram = model.heap.used() + model.branch_heap.used() + model.arena.capacity();
    std::size_t cn_vmm_minus_one = net.non_block_bytes;
    for (int i = 0; i + 1 < net.header.blocks; ++i) cn_vmm_minus_one += spans[std::size_t(i)];
    model.vram_budget = base_vram + cn_vmm_minus_one + floor_pad;
    model::prepare(model, req, attn, 0, stream);
    require(model.buffers.control_stream_ring != nullptr && net.ring_slots == 2,
            "tight budget prepare must carve a 2-slot control_stream_ring");
    if (model.graph_cache) model.graph_cache->clear();
    (void)controlnet::apply_plan(net, plan, stream);
  } else {
    if (model.graph_cache) model.graph_cache->clear();
    (void)controlnet::apply_plan(net, plan, stream);
  }
  require(net.resident_blocks == target_resident, "forced ControlNet resident_blocks mismatch");
  require(net.ring_slots == ring_slots, "forced ControlNet ring_slots mismatch");
}

void verify_disjoint(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes, const char* msg) {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return;
  const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(a), a1 = a0 + a_bytes;
  const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(b), b1 = b0 + b_bytes;
  require(a1 <= b0 || b1 <= a0, msg);
}

struct CancelSentinel : std::runtime_error {
  CancelSentinel() : std::runtime_error("cancel_unwind_sentinel") {}
};

void on_block_cancel(void*, int, int, int block, int, cudaStream_t) {
  if (block >= 15) throw CancelSentinel();
}

}  // namespace

int main() {
  return test_gpu::run("controlnet_ring_parity", [] {
    const gpu::Facts facts = gpu::read(0);
    gpu::Stream stream = gpu::Stream::create(false);

    auto dit = std::make_unique<SyntheticDit>();
    dit->build(facts, linear::Format::int8, false, stream);
    dit->model.plan = plan::open(plan::Settings{});
    dit->model.controlnet = make_synthetic_controlnet(linear::Format::int8, stream);
    if (dit->model.controlnet->heap.is_fallback())
      throw check::Skip{"ControlNet Ring parity requires CUDA VMM support"};

    const Request full_req = make_request({1.0f, 0.5f, 0.0f}, {.strength = 1.25f, .start = 0.0f, .end = 1.0f});
    const plan::Settings eager_attn{.cuda_graph = plan::CudaGraph::off};
    const plan::Settings graph_attn{.cuda_graph = plan::CudaGraph::on};

    dit->model.vram_budget = 0;
    model::prepare(dit->model, full_req, eager_attn, 0, stream);
    require(dit->model.controlnet->resident_blocks == k_cn_blocks && dit->model.buffers.control_stream_ring == nullptr,
            "full budget must keep all synthetic ControlNet blocks resident");
    const Result baseline_full = model::render(dit->model, full_req, eager_attn, stream);

    for (const int res : {0, 1, k_cn_blocks / 2, k_cn_blocks}) {
      for (const bool use_graph : {false, true}) {
        const plan::Settings& attn = use_graph ? graph_attn : eager_attn;
        dit->model.vram_budget = 0;
        force_control_residency(dit->model, full_req, attn, res, stream);
        if (res < k_cn_blocks) {
          const std::size_t cn_ring_bytes =
              std::size_t(dit->model.controlnet->ring_slots) * dit->model.controlnet->stream_pieces.slot_bytes;
          verify_disjoint(dit->model.buffers.control_stream_ring, cn_ring_bytes, dit->model.buffers.video_rows,
                          full_req.video.size() * sizeof(float),
                          "control_stream_ring must not alias video_rows");
        }
        const Result got = model::render(dit->model, full_req, attn, stream);
        const double diff = max_abs_diff(baseline_full.video, got.video);
        std::printf("  full_window res=%d/%d graph=%s max_abs_diff=%g\n", res, k_cn_blocks,
                    use_graph ? "on" : "off", diff);
        require(diff == 0.0, "ControlNet Ring residency/graph mode must match baseline bit-exact");
      }
    }

    const Request partial_req =
        make_request({1.0f, 0.7f, 0.4f, 0.1f, 0.0f}, {.strength = 1.25f, .start = 0.25f, .end = 0.75f});
    dit->model.vram_budget = 0;
    model::prepare(dit->model, partial_req, eager_attn, 0, stream);
    const Result baseline_partial = model::render(dit->model, partial_req, eager_attn, stream);
    for (const int res : {0, k_cn_blocks / 2, k_cn_blocks}) {
      for (const bool use_graph : {false, true}) {
        const plan::Settings& attn = use_graph ? graph_attn : eager_attn;
        dit->model.vram_budget = 0;
        force_control_residency(dit->model, partial_req, attn, res, stream);
        const Result got = model::render(dit->model, partial_req, attn, stream);
        const double diff = max_abs_diff(baseline_partial.video, got.video);
        std::printf("  partial_window res=%d/%d graph=%s max_abs_diff=%g\n", res, k_cn_blocks,
                    use_graph ? "on" : "off", diff);
        require(diff == 0.0, "partial control.start/end with Eager/CUDA Graph must match baseline bit-exact");
      }
    }

    plan::close(dit->model.plan);
    dit.reset();

    auto streamed_dit = std::make_unique<SyntheticDit>();
    streamed_dit->build(facts, linear::Format::int8, true, stream);
    streamed_dit->model.plan = plan::open(plan::Settings{});
    streamed_dit->model.controlnet = make_synthetic_controlnet(linear::Format::int8, stream);

    const std::size_t floor_bytes = vram::steady_floor_bytes(facts.is_wddm, facts.vram);
    const std::size_t tight_budget =
        streamed_dit->model.weights.non_block_bytes + streamed_dit->model.controlnet->non_block_bytes +
        (std::size_t(1400) << 20) + floor_bytes;
    plan::Settings conc_attn{};
    conc_attn.cuda_graph = plan::CudaGraph::off;
    conc_attn.qkv_chunk = 0;
    streamed_dit->model.vram_budget = tight_budget;
    model::prepare(streamed_dit->model, full_req, conc_attn, 0, stream);
    require(streamed_dit->model.resident_blocks < block_count && streamed_dit->model.buffers.stream_ring != nullptr,
            "tight budget must stream DiT blocks concurrently");
    require(streamed_dit->model.controlnet->resident_blocks < k_cn_blocks &&
                streamed_dit->model.buffers.control_stream_ring != nullptr,
            "tight budget must stream ControlNet blocks concurrently");
    const std::size_t dit_ring_bytes = 2 * streamed_dit->model.stream_pieces.slot_bytes;
    const std::size_t cn_ring_bytes =
        std::size_t(streamed_dit->model.controlnet->ring_slots) *
        streamed_dit->model.controlnet->stream_pieces.slot_bytes;
    verify_disjoint(streamed_dit->model.buffers.stream_ring, dit_ring_bytes,
                    streamed_dit->model.buffers.control_stream_ring, cn_ring_bytes,
                    "control_stream_ring must be strictly disjoint from DiT stream_ring");
    verify_disjoint(streamed_dit->model.buffers.control_stream_ring, cn_ring_bytes,
                    streamed_dit->model.buffers.video_rows, full_req.video.size() * sizeof(float),
                    "control_stream_ring must be strictly disjoint from video_rows");

    const Result conc_res = model::render(streamed_dit->model, full_req, conc_attn, stream);
    const double conc_diff = max_abs_diff(baseline_full.video, conc_res.video);
    std::printf("  concurrent dit_res=%d/%d cn_res=%d/%d max_abs_diff=%g\n", streamed_dit->model.resident_blocks,
                block_count, streamed_dit->model.controlnet->resident_blocks, k_cn_blocks, conc_diff);
    require(conc_diff == 0.0, "concurrent DiT + ControlNet streaming must match baseline bit-exact");

    const auto check_park = [&](Heap& heap) {
      const auto before = heap.mapped();
      heap.park(stream, HostPin::unpinned);
      if (tela::os::is_wsl())
        require(!heap.is_parked() && heap.mapped() == before, "WSL2 must preserve partial VMM mappings");
      else
        require(heap.is_parked() && heap.mapped() == 0, "serve park must unmap the heap");
    };
    check_park(streamed_dit->model.heap);
    check_park(streamed_dit->model.controlnet->heap);
    plan::Settings conc_graph_attn{};
    conc_graph_attn.cuda_graph = plan::CudaGraph::on;
    conc_graph_attn.qkv_chunk = 0;
    streamed_dit->model.vram_budget = tight_budget - (std::size_t(128) << 20);
    model::prepare(streamed_dit->model, full_req, conc_graph_attn, 0, stream);
    require(!streamed_dit->model.controlnet->heap.is_parked(),
            "serve Request #2 prepare must rebudget ControlNet via set_resident");
    require(streamed_dit->model.controlnet->heap.mapped() < streamed_dit->model.controlnet->heap.used(),
            "tight serve Request #2 must keep ControlNet streamed instead of blind full restore");
    const Result req2_res = model::render(streamed_dit->model, full_req, conc_graph_attn, stream);
    require(max_abs_diff(baseline_full.video, req2_res.video) == 0.0,
            "serve Request #2 after park/rebudget must match baseline bit-exact");

    Progress cancel_prog{};
    cancel_prog.on_block = &on_block_cancel;
    streamed_dit->model.progress = &cancel_prog;
    bool caught_cancel = false;
    try {
      (void)model::render(streamed_dit->model, full_req, conc_attn, stream);
    } catch (const CancelSentinel&) {
      caught_cancel = true;
    }
    streamed_dit->model.progress = nullptr;
    require(caught_cancel, "cancel callback must trigger unwind mid-step");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());

    const Result post_cancel = model::render(streamed_dit->model, full_req, conc_attn, stream);
    require(max_abs_diff(baseline_full.video, post_cancel.video) == 0.0,
            "render after cancel unwind must recover cleanly and match baseline bit-exact");

    plan::close(streamed_dit->model.plan);
    streamed_dit.reset();
    std::printf("controlnet_ring_parity: PASS\n");
  });
}
