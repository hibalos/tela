#include "common/gpu_support.h"

#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "gpu/profile.h"
#include "tela/engine.h"
#include "kernels/linear/blas.h"
#include "lora/lora.h"
#include "models/h3/cache.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/lora_policy.h"
#include "models/h3/pipeline.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
constexpr std::size_t k_mib = std::size_t(1) << 20;

using test_gpu::VramScope;

void write_raw(const fs::path& path, std::string_view data) {
  std::FILE* f = os::open_file_write(path);
  check::require(f != nullptr && std::fwrite(data.data(), 1, data.size(), f) == data.size(), "write: " + path.string());
  std::fclose(f);
}

void test_heap_va_lifecycle() {
  int cur_dev = -1;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  const VramScope baseline;
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  {
    Heap heap;
    check::require(heap.base_address() == 0 && heap.reserved() == 0 && heap.device() == -1, "fresh Heap must be empty");

    constexpr std::size_t k_words = (4 * k_mib) / sizeof(std::uint32_t);
    std::vector<std::uint32_t> pattern(k_words), got(k_words);
    for (std::size_t i = 0; i < k_words; ++i) pattern[i] = static_cast<std::uint32_t>(i * 2654435761u + 17u);

    auto* p0 = static_cast<std::uint32_t*>(heap.alloc(4 * k_mib));
    CUDA_CHECK(cudaMemcpyAsync(p0, pattern.data(), 4 * k_mib, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::uintptr_t base0 = heap.base_address();
    check::require(base0 != 0 && heap.reserved() > 0 && heap.mapped() >= 4 * k_mib && heap.device() == cur_dev,
                   "Heap::alloc must reserve VA and map pages");

    heap.align_granularity();
    const std::size_t tail = heap.used();
    heap.reserve_host(tail + 2 * k_mib, tail);
    (void)heap.alloc_unmapped(2 * k_mib);
    std::memset(heap.host_mut_at(tail), 0x5A, 2 * k_mib);

    heap.reset();
    check::require(heap.used() == 0 && heap.mapped() == 0 && !heap.has_host() && heap.base_address() == base0 &&
                       heap.device() == cur_dev && Pinned::total_pinned_bytes() == baseline.pins0,
                   "same-device Heap::reset must preserve VA and free pages + pins");
    (void)heap.alloc(2 * k_mib);
    check::require(heap.base_address() == base0, "post-reset alloc must reuse VA");

    heap.release_va();
    heap.release_va();
    check::require(heap.base_address() == 0 && heap.reserved() == 0 && heap.mapped() == 0 && heap.device() == -1 &&
                       !heap.has_host(),
                   "Heap::release_va must free VA and pages idempotently");
    baseline.check_clean("Heap::release_va");

    auto* p2 = static_cast<std::uint32_t*>(heap.alloc(4 * k_mib));
    check::require(heap.base_address() != 0 && heap.device() == cur_dev, "Heap must re-reserve VA after release_va");
    CUDA_CHECK(cudaMemcpyAsync(p2, pattern.data(), 4 * k_mib, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    heap.park(stream);
    check::require(heap.is_parked() && heap.mapped() == 0, "park must unmap pages");
    heap.restore(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(got.data(), p2, 4 * k_mib, cudaMemcpyDeviceToHost));
    check::require(!heap.is_parked() && got == pattern, "re-reserved Heap corrupted across park/restore");
  }

  baseline.check_clean("~Heap");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_graph_cache_blas_and_overlap() {
  model::DitGraphCache cache;
  const model::WarmShapeKey s1{.rows = 1024, .qkv_chunk = 0, .swiglu_chunk = 2048};
  cache.mark_warmed(s1);
  cache.clear();
  check::require(cache.entries.empty() && cache.warmed_shapes.empty() && !cache.is_warmed(s1) && cache.clock == 0,
                 "DitGraphCache::clear must clear entries and warmed_shapes");
  cache.mark_warmed(s1);
  static_cast<model::GraphCache<model::GraphKey, perf::FusionList, model::k_max_graph_entries,
                                model::WarmShapeKey>&>(cache)
      .clear();
  check::require(cache.warmed_shapes.empty() && !cache.is_warmed(s1), "base GraphCache::clear must clear warmed_shapes");

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  constexpr int k_dim = 16;
  constexpr std::size_t k_elems = std::size_t(k_dim) * k_dim, k_bytes = k_elems * sizeof(float);
  std::vector<float> h_a(k_elems, 0.f), h_b(k_elems, 0.f), h_c(k_elems, 0.f);
  for (int i = 0; i < k_dim; ++i) h_a[std::size_t(i) * k_dim + i] = 2.f, h_b[std::size_t(i) * k_dim + i] = 3.f;
  Arena arena;
  arena.resize(3 * k_bytes + 4096);
  auto *d_a = reinterpret_cast<float*>(arena.at(0)), *d_b = reinterpret_cast<float*>(arena.at(k_bytes)),
       *d_c = reinterpret_cast<float*>(arena.at(2 * k_bytes));
  CUDA_CHECK(cudaMemcpyAsync(d_a, h_a.data(), k_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_b, h_b.data(), k_bytes, cudaMemcpyHostToDevice, stream));
  linear::sgemm_rm(false, false, k_dim, k_dim, k_dim, 1.f, d_a, k_dim, d_b, k_dim, 0.f, d_c, k_dim, false, nullptr, 0,
                   stream);
  CUDA_CHECK(cudaMemcpyAsync(h_c.data(), d_c, k_bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int i = 0; i < int(k_elems); ++i)
    check::require(std::fabs(h_c[i] - ((i / k_dim == i % k_dim) ? 6.f : 0.f)) < 1e-4f, "cuBLASLt GEMM mismatch");
  arena.release();
  CUDA_CHECK(cudaStreamDestroy(stream));

  std::atomic<int> ov_a{0}, ov_b{0};
  int saw_a = 0, saw_b = 0;
  auto make_enc = [](std::atomic<int>& active, bool enable, int& saw) {
    engine::Encoders enc{};
    enc.prepare = [](const tela_inputs&, const engine::Geometry&, bool, bool, bool, bool, bool) {};
    enc.should_overlap = [enable] { return enable; };
    enc.set_overlap = [&active](bool on) { active.fetch_add(on ? 1 : -1, std::memory_order_acq_rel); };
    enc.prompt = [&active, &saw](const tela_inputs&, const engine::Geometry&) {
      saw = active.load(std::memory_order_acquire);
      return engine::Prompt{std::vector<__nv_bfloat16>(std::size_t(4) * model::text_dim), std::vector<std::uint8_t>(4, 1)};
    };
    enc.sheets = [](const tela_inputs&, const engine::Geometry& g) {
      const int h = g.sheets[0].height / 16, w = g.sheets[0].width / 16;
      return std::vector<engine::Sheet>{{std::vector<float>(std::size_t(24) * h * w, 1.f), h, w, {}}};
    };
    return enc;
  };
  std::vector<std::uint8_t> rgb(std::size_t(64) * 64 * 3, 42);
  tela_inputs in{};
  in.prompt = "overlap", in.sheet = rgb.data(), in.sheet_width = 64, in.sheet_height = 64, in.width = 64, in.height = 64,
  in.frames = 1;
  engine::PackSettings ps{};
  ps.audio_mode = engine::AudioMode::none;
  const engine::Geometry g = engine::geometry(in, ps);
  engine::Cache ca("a", make_enc(ov_a, true, saw_a)), cb("b", make_enc(ov_b, false, saw_b));
  (void)ca.refresh(in, g), (void)cb.refresh(in, g);
  check::require(saw_a == 1 && ov_a.load() == 0 && saw_b == 0 && ov_b.load() == 0, "Cache overlap must be per-instance");
}

void test_engine_rollback_and_free_vram() {
  int cur_dev = -1;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  const VramScope baseline;

  const fs::path bad_hdr = check::scratch("lifecycle_corrupt_hdr.safetensors"),
                 stub_a = check::scratch("lifecycle_stub_a.safetensors"),
                 stub_b = check::scratch("lifecycle_stub_b.safetensors"),
                 bad_lora = check::scratch("lifecycle_bad_lora.safetensors"),
                 ok_lora = check::scratch("lifecycle_ok_lora.safetensors");
  write_raw(bad_hdr, "not safetensors"), write_raw(bad_lora, "bad lora");
  {
    constexpr int k_rank = 4, k_cols = model::heads * model::head_dim;
    std::vector<std::uint16_t> w(64, 0x3f80), a(std::size_t(k_rank) * k_cols, 0x3c00),
        b(std::size_t(model::hidden) * k_rank, 0x3c00);
    auto tv = [](const std::vector<std::uint16_t>& v, std::vector<std::int64_t> shape) {
      return TensorView{Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * 2};
    };
    const std::vector<std::pair<std::string, TensorView>> h3_stub{{"blocks.0.attn.qkv_proj.weight", tv(w, {8, 8})}};
    write_safetensors(stub_a, h3_stub), write_safetensors(stub_b, h3_stub);
    write_safetensors(ok_lora, std::vector<std::pair<std::string, TensorView>>{
                                   {"blocks.0.attn.out_proj.lora_A.weight", tv(a, {k_rank, k_cols})},
                                   {"blocks.0.attn.out_proj.lora_B.weight", tv(b, {model::hidden, k_rank})}});
  }

  const std::string opt_bad_hdr = "checkpoint=" + bad_hdr.string(), opt_stub_b = "checkpoint=" + stub_b.string();
  const char *a_bad_hdr[] = {opt_bad_hdr.c_str()}, *a_stub_b[] = {opt_stub_b.c_str()};
  check::require(tela_open(a_bad_hdr, 1) == nullptr && std::strlen(tela_error(nullptr)) > 0, "failed tela_open");
  baseline.check_clean("failed tela_open");
  check::require(tela_open(a_stub_b, 1) == nullptr && std::strlen(tela_error(nullptr)) > 0, "mid-load failed tela_open");
  baseline.check_clean("mid-load failed tela_open");

  {
    auto stream = gpu::Stream::create();
    model::Model m;
    m.profile = gpu::pick(gpu::read(cur_dev), {});
    m.plan = plan::open(plan::Settings{});
    auto* hp = static_cast<std::uint32_t*>(m.heap.alloc(4 * k_mib));
    constexpr std::size_t k_words = (4 * k_mib) / sizeof(std::uint32_t);
    std::vector<std::uint32_t> pattern(k_words), got(k_words);
    for (std::size_t i = 0; i < k_words; ++i) pattern[i] = static_cast<std::uint32_t>(i * 2654435761u + 99u);
    CUDA_CHECK(cudaMemcpyAsync(hp, pattern.data(), 4 * k_mib, cudaMemcpyHostToDevice, stream));
    m.heap.align_granularity();
    const std::size_t tail = m.heap.used();
    m.heap.reserve_host(tail + 2 * k_mib, tail);
    (void)m.heap.alloc_unmapped(2 * k_mib);
    m.arena.resize(4 * k_mib);
    m.refiner_pinned = Pinned::unpinned(k_mib);
    m.graph_cache = std::make_unique<model::DitGraphCache>();
    m.graph_cache->mark_warmed(model::WarmShapeKey{.rows = 512});

    const std::array bad_loras = {lora::File{bad_lora, 1.f, lora::Apply::branch}};
    check::require(!check::error_of([&] { (void)lora::open(bad_loras, model::linears(), model::lora_policy()); }).empty(),
                   "corrupt branch LoRA must throw");

    const std::array ok_loras = {lora::File{ok_lora, 1.f, lora::Apply::branch}};
    const std::vector<lora::Linear> lins = model::linears();
    const lora::Stack stack = lora::open(ok_loras, lins, model::lora_policy());
    std::size_t br_bytes = 0;
    for (const lora::Linear& lin : lins)
      br_bytes += lora::factor_bytes(stack, lora::Apply::branch, lin.key);
    check::require(br_bytes > 0, "valid branch LoRA must require device factor bytes");
    auto* br_ptr = static_cast<std::uint32_t*>(m.branch_heap.alloc(br_bytes));
    CUDA_CHECK(cudaMemsetAsync(br_ptr, 0x3C, br_bytes, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check::require(m.branch_heap.mapped() >= br_bytes, "branch_heap must map factor bytes");

    m.graph_cache.reset();
    m.arena.release();
    m.heap.park(stream, HostPin::unpinned);
    m.branch_heap.park(stream, HostPin::unpinned);
    m.heap.unpin_host();
    m.branch_heap.unpin_host();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check::require(m.heap.is_parked() && m.heap.mapped() == 0 && m.branch_heap.is_parked() &&
                       m.branch_heap.mapped() == 0 && m.arena.capacity() == 0 && !m.graph_cache,
                   "parking real Model heaps must unmap all VRAM");
    baseline.check_clean("real Model heap park");

    m.heap.restore(stream);
    m.branch_heap.restore(stream);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), hp, 4 * k_mib, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check::require(!m.heap.is_parked() && !m.branch_heap.is_parked() && got == pattern,
                   "real Model heap contents corrupted across park/restore");

    plan::close(m.plan);
    m.refiner_pinned.reset();
    m.branch_heap.release_va();
    m.heap.release_va();
    check::require(m.heap.base_address() == 0 && m.branch_heap.base_address() == 0 && m.heap.mapped() == 0 &&
                       m.branch_heap.mapped() == 0,
                   "release_va must drop all mappings");
  }
  baseline.check_clean("real Model release_va");

  const std::string real_ckpt = os::env_var("H3_LIFECYCLE_CHECKPOINT");
  if (!real_ckpt.empty() && fs::is_regular_file(real_ckpt)) {
    const std::string opt_ckpt = "checkpoint=" + real_ckpt;
    const char* a_open[] = {opt_ckpt.c_str(), "lora=none"};
    tela_engine* eng = tela_open(a_open, 2);
    check::require(eng != nullptr, std::string("real tela_open failed: ") + tela_error(nullptr));
    check::require(tela_free_vram(eng) == 0, std::string("real tela_free_vram failed: ") + tela_error(eng));
    baseline.check_clean("real tela_free_vram");
    check::require(tela_set(eng, a_bad_hdr, 1) == 1, "bad checkpoint tela_set must fail");
    tela_close(eng);
    baseline.check_clean("real tela_close");
  }

  for (const fs::path& p : {bad_hdr, stub_a, stub_b, bad_lora, ok_lora}) { std::error_code ec; fs::remove(p, ec); }
}

}

int main() {
  return test_gpu::run("core_heap_lifecycle", [] {
    test_heap_va_lifecycle();
    test_graph_cache_blas_and_overlap();
    test_engine_rollback_and_free_vram();
  });
}
