#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/dit.h"
#include "models/seedvr2/options.h"
#include "common/gpu_support.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::seedvr2;
namespace fs = std::filesystem;

double rel_l2_f32(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "rel_l2_f32 size mismatch");
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output");
    const double d = double(a[i]) - double(b[i]);
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

fs::path build_mini_dit_ckpt(const fs::path& path) {
  constexpr int D = 256, H_MLP = 256, DEPTH = 3, MM_LAYERS = 1, fpa = 21;
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
  std::vector<std::vector<__half>> storage_f16;
  std::vector<std::vector<float>> storage_f32;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_f16 = [&](std::string name, std::vector<std::int64_t> shape, float fill = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<__half> buf(n);
    for (std::size_t i = 0; i < n; ++i) buf[i] = __float2half_rn(fill != 999.0f ? fill : dist(rng));
    storage_f16.push_back(std::move(buf));
    const auto& back = storage_f16.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f16, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(__half)});
  };
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, std::vector<float> vals) {
    storage_f32.push_back(std::move(vals));
    const auto& back = storage_f32.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };
  auto add_lin = [&](const std::string& stem, int rows, int cols, bool with_bias) {
    add_f16(stem + ".weight", {rows, cols});
    if (with_bias) add_f16(stem + ".bias", {rows}, 0.0f);
  };

  add_f16("positive_conditioning", {4, k_txt_in_dim});
  add_f16("negative_conditioning", {3, k_txt_in_dim});
  add_lin("vid_in.proj", D, k_vid_in_patch_cols, true);
  add_lin("txt_in", D, k_txt_in_dim, true);
  add_lin("emb_in.proj_in", D, k_sinusoidal_dim, true);
  add_lin("emb_in.proj_hid", D, D, true);
  add_lin("emb_in.proj_out", 6 * D, D, true);
  add_lin("vid_out.proj", k_vid_out_patch_rows, D, true);
  add_f16("vid_out_norm.weight", {D}, 1.0f);
  add_f16("vid_out_ada.out_shift", {D}, 0.0f);
  add_f16("vid_out_ada.out_scale", {D}, 1.0f);

  std::vector<float> freqs(fpa);
  for (int k = 0; k < fpa; ++k) freqs[k] = static_cast<float>(1.0 / std::pow(10000.0, double(2 * k) / 42.0));

  for (int i = 0; i < DEPTH; ++i) {
    const std::string bp = "blocks." + std::to_string(i) + ".";
    add_f32(bp + "attn.rope.rope.freqs", {fpa}, freqs);
    const bool shared = (i >= MM_LAYERS);
    const std::vector<const char*> branches = shared ? std::vector<const char*>{"all"} : std::vector<const char*>{"vid", "txt"};
    for (const char* br : branches) {
      const std::string ap = bp + "ada." + br + ".";
      add_f16(ap + "attn_shift", {D}, 0.0f);
      add_f16(ap + "attn_scale", {D}, 1.0f);
      add_f16(ap + "attn_gate", {D}, 0.5f);
      add_f16(ap + "mlp_shift", {D}, 0.0f);
      add_f16(ap + "mlp_scale", {D}, 1.0f);
      add_f16(ap + "mlp_gate", {D}, 0.5f);
      add_f16(bp + "attn.norm_q." + br + ".weight", {128}, 1.0f);
      add_f16(bp + "attn.norm_k." + br + ".weight", {128}, 1.0f);
      add_lin(bp + "attn.proj_qkv." + br, 3 * D, D, false);
      add_lin(bp + "attn.proj_out." + br, D, D, true);
      const std::string mp = bp + "mlp." + br + ".";
      add_lin(mp + "proj_in_gate", H_MLP, D, false);
      add_lin(mp + "proj_in", H_MLP, D, false);
      add_lin(mp + "proj_out", D, H_MLP, false);
    }
  }
  write_safetensors(path, entries);
  return path;
}

void verify_ring_slots1_and_dual_lease_raii(cudaStream_t stream) {
  constexpr std::size_t k_slot = std::size_t(1) << 20;
  constexpr int k_pieces = 6;
  Pinned host(k_pieces * k_slot);
  std::mt19937_64 rng(998877);
  for (std::size_t i = 0; i < host.size() / 8; ++i)
    reinterpret_cast<std::uint64_t*>(host.data())[i] = rng();

  Pieces pieces;
  pieces.slot_bytes = k_slot;
  for (int p = 0; p < k_pieces; ++p)
    pieces.copies.push_back({Copy{host.data() + std::size_t(p) * k_slot, 0, k_slot}});

  Pinned check_a(k_slot), check_b(k_slot);

  // 1. ring_slots = 1 single-slot sequential streaming
  {
    Arena arena;
    arena.resize(k_slot);
    Ring ring(pieces, 1, static_cast<std::byte*>(arena.at(0)), stream);
    for (int p = 0; p < k_pieces; ++p) {
      auto g = ring.lease(p);
      CUDA_CHECK(cudaMemcpyAsync(check_a.data(), g.ptr, k_slot, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      require(std::memcmp(check_a.data(), host.data() + std::size_t(p) * k_slot, k_slot) == 0,
              "ring_slots=1 payload mismatch at piece " + std::to_string(p));
    }
  }

  // 2. Ring::lease_pair exception-unwind FIFO RAII + partial-acquire rollback
  {
    Arena arena;
    arena.resize(2 * k_slot);
    Ring ring(pieces, 2, static_cast<std::byte*>(arena.at(0)), stream);

    bool threw_body = false;
    try {
      auto pair = ring.lease_pair(0, 1);
      require(pair.first != nullptr && pair.second != nullptr && pair.first != pair.second,
              "lease_pair must acquire 2 distinct slots");
      CUDA_CHECK(cudaMemcpyAsync(check_a.data(), pair.first, k_slot, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(check_b.data(), pair.second, k_slot, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      require(std::memcmp(check_a.data(), host.data(), k_slot) == 0 &&
                  std::memcmp(check_b.data(), host.data() + k_slot, k_slot) == 0,
              "lease_pair bytes mismatch");
      throw std::runtime_error("forced_unwind");
    } catch (const std::runtime_error&) {
      threw_body = true;
    }
    require(threw_body, "lease_pair body throw must propagate");

    // Partial-acquire failure: p0 valid, p1 out-of-range must roll back p0 cleanly.
    bool threw_partial = false;
    try {
      auto bad = ring.lease_pair(2, 999);
      (void)bad;
    } catch (const std::exception&) {
      threw_partial = true;
    }
    require(threw_partial, "lease_pair out-of-range p1 must throw and roll back p0");

    // Subsequent leases after both unwinds must still work cleanly.
    for (int p = 3; p < k_pieces; ++p) {
      auto g = ring.lease(p);
      CUDA_CHECK(cudaMemcpyAsync(check_a.data(), g.ptr, k_slot, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      require(std::memcmp(check_a.data(), host.data() + std::size_t(p) * k_slot, k_slot) == 0,
              "post-unwind ring lease mismatch");
    }
  }
}

void verify_residency_and_graph_parity(cudaStream_t stream) {
  const check::ScratchDir tmp("residency_graph_parity");
  const fs::path ckpt_path = build_mini_dit_ckpt(tmp.dir / "mini_dit.safetensors");
  auto st = std::make_shared<const Safetensors>(ckpt_path);
  const auto arch_opt = probe_arch(*st);
  require(arch_opt.has_value(), "probe_arch failed on mini synthetic DiT");
  const ArchConfig arch = *arch_opt;

  constexpr int T = 2, H = 4, W = 4;
  const std::size_t elems = std::size_t(k_latent_channels) * T * H * W;
  std::mt19937 rng(314159);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> h_x(elems), h_cond(elems);
  for (std::size_t i = 0; i < elems; ++i) {
    h_x[i] = dist(rng);
    h_cond[i] = dist(rng);
  }

  Arena dx, dc, dout;
  dx.resize(elems * sizeof(float));
  dc.resize(elems * sizeof(float));
  dout.resize(elems * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(dx.at(0), h_x.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dc.at(0), h_cond.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));

  auto eval = [&](SeedVr2Dit& d, float t, plan::CudaGraph gm) {
    d.forward(reinterpret_cast<const float*>(dx.at(0)), reinterpret_cast<const float*>(dc.at(0)),
              reinterpret_cast<float*>(dout.at(0)), T, H, W, t, false, gm, 0, stream);
    std::vector<float> out(elems);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), dout.at(0), elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    return out;
  };

  // 1. Full resident: eager == graph, repeated-run bit-exactness (rel_l2 == 0.0)
  SeedVr2Dit dit;
  dit.set_device(0);
  dit.load(st, arch, linear::Format::bf16, 0, {}, stream);
  require(dit.resident_blocks() == arch.depth, "full budget must keep all blocks resident");

  const auto eager_1000 = eval(dit, 1000.0f, plan::CudaGraph::off);
  const auto eager_500 = eval(dit, 500.0f, plan::CudaGraph::off);
  for (int rep = 0; rep < 3; ++rep) {
    const auto g_1000 = eval(dit, 1000.0f, plan::CudaGraph::on);
    const auto g_500 = eval(dit, 500.0f, plan::CudaGraph::on);
    require(rel_l2_f32(g_1000, eager_1000) == 0.0, "graph vs eager t=1000 rel_l2 != 0.0");
    require(rel_l2_f32(g_500, eager_500) == 0.0, "graph vs eager t=500 rel_l2 != 0.0");
  }

  // 2. full -> park (free_vram) -> restore -> graph replay
  dit.free_vram(stream);
  const auto after_park_eager = eval(dit, 1000.0f, plan::CudaGraph::off);
  const auto after_park_graph = eval(dit, 1000.0f, plan::CudaGraph::on);
  require(rel_l2_f32(after_park_eager, eager_1000) == 0.0, "post-park eager restore rel_l2 != 0.0");
  require(rel_l2_f32(after_park_graph, eager_1000) == 0.0, "post-park graph restore rel_l2 != 0.0");

  // 3. Rebudget down to tight streaming budget (resident_blocks < depth) -> bit-exact parity
  dit.release_vram();
  dit.load(st, arch, linear::Format::bf16, std::size_t(1) << 20, {}, stream);
  require(dit.resident_blocks() < arch.depth, "rebudget to 1 MiB must force Ring streaming");
  const auto streamed_1000 = eval(dit, 1000.0f, plan::CudaGraph::off);
  require(rel_l2_f32(streamed_1000, eager_1000) == 0.0, "rebudget Ring-streamed output rel_l2 != 0.0");

  // 4. Park while streamed -> restore -> bit-exact parity; then rebudget back to full -> graph parity
  dit.free_vram(stream);
  const auto streamed_restored = eval(dit, 500.0f, plan::CudaGraph::off);
  require(rel_l2_f32(streamed_restored, eager_500) == 0.0, "streamed park->restore rel_l2 != 0.0");
  dit.free_vram(stream);
  dit.rebudget(0, stream);
  require(dit.resident_blocks() == arch.depth, "rebudget(0) from parked streamed must restore full residency");
  const auto rebudget_full_graph = eval(dit, 1000.0f, plan::CudaGraph::on);
  require(rel_l2_f32(rebudget_full_graph, eager_1000) == 0.0, "rebudget-to-full graph rel_l2 != 0.0");
  dit.release_vram();

  // 5. Direct Heap full -> park -> rebudget/pin_host_tail -> restore -> release_va
  {
    constexpr std::size_t k_mib = std::size_t(1) << 20;
    Heap heap;
    auto* p = static_cast<std::uint32_t*>(heap.alloc(2 * k_mib));
    std::vector<std::uint32_t> pat((2 * k_mib) / sizeof(std::uint32_t)), got(pat.size(), 0u);
    for (std::size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<std::uint32_t>(i * 747796405u + 2891336453u);
    CUDA_CHECK(cudaMemcpyAsync(p, pat.data(), 2 * k_mib, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    heap.park(stream);
    require(heap.is_parked() && heap.mapped() == 0, "Heap park must unmap all VRAM pages");
    heap.restore(stream);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), p, 2 * k_mib, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(!heap.is_parked() && got == pat, "Heap park->restore data integrity mismatch");
    heap.release_va();
  }
}

}  // namespace

int main() {
  return test_gpu::run("residency_and_graph_parity", [] {
    const gpu::Stream stream = gpu::Stream::create(true);
    // Warm CUDA context + cuBLASLt singleton handles once before capturing steady-state VramScope baseline.
    verify_residency_and_graph_parity(stream.get());
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    test_gpu::VramScope vram;
    verify_residency_and_graph_parity(stream.get());
    verify_ring_slots1_and_dual_lease_raii(stream.get());
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    vram.check_clean("residency_and_graph_parity");
    std::printf("PASS residency_and_graph_parity: eager==graph, repeat rel_l2=0, park/rebudget/restore, ring_slots=1 & "
                "lease_pair RAII, delta_free=0\n");
  });
}
