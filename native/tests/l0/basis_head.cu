#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/safetensors.h"
#include "models/common/horizon_basis.h"
#include "models/h3/config.h"
#include "models/h3/step_head.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

float det_val(std::uint32_t& s, float scale) {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
std::vector<T> fill_rand(std::size_t n, std::uint32_t& s, float scale = 0.25f) {
  std::vector<T> out(n);
  for (T& x : out) {
    const float v = det_val(s, scale);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) x = __float2bfloat16_rn(v);
    else if constexpr (std::is_same_v<T, __half>) x = __float2half(v);
    else x = v;
  }
  return out;
}

template <class T>
TensorView view_of(Dtype dt, std::vector<std::int64_t> shape, const std::vector<T>& v) {
  return {dt, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(T), 0};
}

std::vector<__nv_bfloat16> d2h_bf16(const __nv_bfloat16* d, std::size_t n, cudaStream_t stream) {
  std::vector<__nv_bfloat16> out(n);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), d, n * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return out;
}

void verify_materialize(int out_dim, int in_dim, int basis_count, int rank, float scale, float base_scale,
                        std::uint32_t seed, cudaStream_t stream, const char* tag) {
  std::uint32_t s1 = seed + 1, s2 = seed + 2, s3 = seed + 3, cs = seed + 4;
  const auto base_h = fill_rand<__nv_bfloat16>(std::size_t(out_dim) * in_dim, s1);
  const auto a_h = fill_rand<__nv_bfloat16>(std::size_t(rank) * in_dim, s2);
  const auto b_h = fill_rand<__nv_bfloat16>(std::size_t(basis_count) * out_dim * rank, s3);
  std::vector<float> c_h(static_cast<std::size_t>(basis_count), 0.f);
  double csum = 0.0;
  for (float& v : c_h) csum += (v = std::fabs(det_val(cs, 1.f)));
  for (float& v : c_h) v = float(double(v) / csum);

  const std::size_t sc_bytes = basis::scratch_bytes(out_dim, rank, basis_count);
  Arena dev;
  dev.resize(sc_bytes + (base_h.size() * 2 + a_h.size() + b_h.size()) * 2 + 4096);
  Bump b = Bump::over(dev.at(0), dev.capacity());
  auto h2d = [&](const std::vector<__nv_bfloat16>& h) {
    auto* d = b.alloc<__nv_bfloat16>(h.size(), 256);
    CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice, stream));
    return d;
  };
  auto *d_base = h2d(base_h), *d_a = h2d(a_h), *d_b = h2d(b_h), *d_out = b.alloc<__nv_bfloat16>(base_h.size(), 256);
  basis::materialize(d_base, {d_a, d_b, basis_count, out_dim, in_dim, rank, scale}, c_h, base_scale, d_out,
                     b.alloc(sc_bytes, 256), sc_bytes, stream);
  const auto got = d2h_bf16(d_out, base_h.size(), stream);

  const std::size_t b_elems = std::size_t(out_dim) * rank;
  std::vector<double> b_eff(b_elems, 0.0);
  for (std::size_t i = 0; i < b_elems; ++i)
    for (int k = 0; k < basis_count; ++k)
      b_eff[i] += double(c_h[std::size_t(k)]) * double(__bfloat162float(b_h[std::size_t(k) * b_elems + i]));

  double diff_sq = 0.0, ref_sq = 0.0;
  for (int o = 0; o < out_dim; ++o)
    for (int j = 0; j < in_dim; ++j) {
      double dot = 0.0;
      if (scale != 0.f)
        for (int r = 0; r < rank; ++r)
          dot += b_eff[std::size_t(o) * rank + r] * double(__bfloat162float(a_h[std::size_t(r) * in_dim + j]));
      const double want = double(base_scale) * double(__bfloat162float(base_h[std::size_t(o) * in_dim + j])) + double(scale) * dot;
      const double d = double(__bfloat162float(got[std::size_t(o) * in_dim + j])) - want;
      diff_sq += d * d;
      ref_sq += want * want;
    }
  const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
  check::require(rel < 5e-3, std::string(tag) + ": rel_l2=" + std::to_string(rel));
}

void test_load_f32_and_select_head(cudaStream_t stream) {
  const check::ScratchDir tmp("basis_head_l0");
  const fs::path f32_path = tmp.dir / "af2_f32_ref2va.safetensors", rt_path = tmp.dir / "rt_export.safetensors";
  constexpr int k_rank = 8, k_basis = 4;
  std::uint32_t s = 9001u, s1 = 51u, s2 = 52u;
  const auto va = fill_rand<float>(std::size_t(k_rank) * model::hidden, s, 0.1f);
  const auto vb = fill_rand<float>(std::size_t(k_basis) * model::video_in * k_rank, s, 0.1f);
  const auto aa = fill_rand<__half>(std::size_t(k_rank) * model::hidden, s, 0.1f);
  const auto ab = fill_rand<__half>(std::size_t(k_basis) * model::audio_in * k_rank, s, 0.1f);
  write_safetensors(
      f32_path,
      std::array<std::pair<std::string, TensorView>, 4>{{
          {"proj_out.basis_proj.lora_A.weight", view_of(Dtype::f32, {k_rank, model::hidden}, va)},
          {"proj_out.basis_proj.lora_B.weight", view_of(Dtype::f32, {k_basis * model::video_in, k_rank}, vb)},
          {"audio_proj_out.basis_proj.lora_A.weight", view_of(Dtype::f16, {k_rank, model::hidden}, aa)},
          {"audio_proj_out.basis_proj.lora_B.weight", view_of(Dtype::f16, {k_basis * model::audio_in, k_rank}, ab)},
      }},
      std::array<std::pair<std::string, std::string>, 2>{{
          {"horizon_basis", "triangular"}, {"horizon_final_step_scale", "0.6"},
      }});

  const Safetensors st(f32_path);
  Heap heap, rt_heap;
  const auto vw = fill_rand<__nv_bfloat16>(std::size_t(model::video_in) * model::hidden, s1);
  const auto aw = fill_rand<__nv_bfloat16>(std::size_t(model::audio_in) * model::hidden, s2);
  auto put = [&](const auto& v) {
    auto* d = static_cast<__nv_bfloat16*>(heap.alloc(v.size() * 2, 256));
    CUDA_CHECK(cudaMemcpyAsync(d, v.data(), v.size() * 2, cudaMemcpyHostToDevice, stream));
    return d;
  };
  model::StepHead head{.video_w = put(vw), .audio_w = put(aw),
                       .video_b = static_cast<float*>(heap.alloc(model::video_in * 4, 256)),
                       .audio_b = static_cast<float*>(heap.alloc(model::audio_in * 4, 256))};
  model::load_basis_head({&st, f32_path, 0.8f}, heap, true, head, true, stream, nullptr);
  check::require(head.kind == model::HeadKind::horizon_basis && head.basis_in_main_heap &&
                     head.dyn_bias_elems() == 0 && head.scratch_bytes() > 0, "basis head loaded");

  const model::HeadScratch hs{static_cast<__nv_bfloat16*>(heap.alloc(head.dyn_weight_elems() * 2, 256)), nullptr,
                              heap.alloc(head.scratch_bytes(), 256), head.scratch_bytes()};
  const std::array<float, 4> c4{0.25f, 0.25f, 0.25f, 0.25f};
  check::require(!check::error_of([&] {
                   basis::materialize(head.video_w, head.video_basis, c4, 1.f,
                                      const_cast<__nv_bfloat16*>(head.video_w), hs.scratch, hs.scratch_bytes, stream);
                 }).empty(), "aliased out_w == base_w throws");

  auto run_audio = [&](float shift_to) {
    const model::HeadView hv = model::select_head(head, true, {0.9f, 0.5f, 12.f, shift_to}, hs, stream);
    check::require(hv.bias == head.audio_b, "bias pointer unchanged");
    const auto got = d2h_bf16(hv.weight, aw.size(), stream);
    std::array<float, k_basis> coeffs{};
    basis::coeffs(basis::Kind::triangular, 0.9f, 0.5f, 12.f, coeffs, shift_to);
    const std::size_t b_elems = std::size_t(model::audio_in) * k_rank;
    std::vector<double> b_eff(b_elems, 0.0);
    for (std::size_t i = 0; i < b_elems; ++i)
      for (int k = 0; k < k_basis; ++k)
        b_eff[i] += double(coeffs[std::size_t(k)]) * double(__half2float(ab[std::size_t(k) * b_elems + i]));
    std::vector<double> want(aw.size(), 0.0);
    for (int o = 0; o < model::audio_in; ++o)
      for (int j = 0; j < model::hidden; ++j) {
        double dot = 0.0;
        for (int r = 0; r < k_rank; ++r)
          dot += b_eff[std::size_t(o) * k_rank + r] * double(__half2float(aa[std::size_t(r) * model::hidden + j]));
        want[std::size_t(o) * model::hidden + j] =
            double(__bfloat162float(aw[std::size_t(o) * model::hidden + j])) + 0.8 * dot;
      }
    const auto p = test_gpu::compare_parity(got.data(), want.data(), want.size(), true);
    check::require(p.rel_l2 < 5e-3 && p.rms_ratio >= 0.98 && p.rms_ratio <= 1.02,
                   "select_head audio FP64 oracle mismatch: rel_l2=" + std::to_string(p.rel_l2));
    return got;
  };
  const auto out0 = run_audio(12.f), out1 = run_audio(3.f);
  double max_d = 0.0;
  for (std::size_t i = 0; i < aw.size(); ++i)
    max_d = std::max(max_d, std::abs(double(__bfloat162float(out0[i])) - double(__bfloat162float(out1[i]))));
  check::require(max_d > 1e-4, "audio shift_to=3 diverges from shift_to=12");

  const basis::ExportData exp = basis::prepare_export(st, f32_path, model::basis_streams(true), 0.8f, "model.diffusion_model.");
  SafetensorsStreamWriter writer(rt_path, exp.specs, exp.metadata);
  for (const auto& p : exp.payloads) writer.write_host(p.data(), p.size());
  writer.finish();
  const Safetensors rt_st(rt_path);
  model::StepHead rt_head = head;
  rt_head.kind = model::HeadKind::plain;
  model::load_basis_head({&rt_st, rt_path, 1.f}, rt_heap, true, rt_head, true, stream, nullptr);
  check::require(std::fabs(rt_head.video_basis.scale - 0.8f) < 1e-6f && std::fabs(rt_head.audio_basis.scale - 0.8f) < 1e-6f,
                 "export + reload preserves scale=0.8");
}

}

int main() {
  return test_gpu::run("basis_head", [] {
    auto stream = gpu::Stream::create();
    struct Case { int o, i, k, r; float s, bs; std::uint32_t seed; const char* tag; };
    for (const Case& c : std::array<Case, 6>{{
             {96, 5376, 128, 256, 1.f, 1.f, 100u, "video_96x5376_K128_r256"},
             {32, 5376, 128, 256, 0.75f, 1.f, 200u, "audio_32x5376_K128_r256"},
             {16, 32, 8, 8, 0.5f, 1.f, 300u, "small_16x32_K8_r8"},
             {16, 32, 300, 8, 0.75f, 1.f, 400u, "multi_tile_K300"},
             {16, 32, 8, 8, 0.5f, 0.85f, 500u, "non_unit_base_scale"},
             {16, 32, 8, 8, 0.f, 1.f, 600u, "scale_zero_fast_path"}}})
      verify_materialize(c.o, c.i, c.k, c.r, c.s, c.bs, c.seed, stream, c.tag);
    verify_materialize(16, 40, 4, 8, 0.5f, 1.f, 700u, stream, "small_aligned_16x40_r8");
    test_load_f32_and_select_head(stream);
  });
}
