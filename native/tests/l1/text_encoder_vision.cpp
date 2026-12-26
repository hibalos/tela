#include "common/gpu_support.h"
#include "common/text_encoder_test.h"
#include "core/check.h"
#include "core/ring.h"
#include "kernels/norm/norm.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>


namespace {

using namespace tela;
using namespace tela::text_encoder;

struct Frames {
  std::vector<std::vector<std::uint8_t>> rgb;
  int h = 0, w = 0;
};

Frames frames_of(const Safetensors& dump, const std::string& key, int take) {
  const TensorView& v = dump.at(key);
  Frames f{{}, int(v.shape[1]), int(v.shape[2])};
  const auto* x = reinterpret_cast<const float*>(v.data);
  const std::size_t n = std::size_t(f.h) * f.w * 3;
  for (int i = 0; i < std::min<int>(take, int(v.shape[0])); ++i) {
    std::vector<std::uint8_t> rgb(n);
    for (std::size_t j = 0; j < n; ++j) rgb[j] = std::uint8_t(std::lround(std::clamp(x[i * n + j], 0.f, 1.f) * 255.f));
    f.rgb.push_back(std::move(rgb));
  }
  return f;
}

double rel_l2_slice(const __nv_bfloat16* got, const std::vector<float>& want, std::size_t count) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const double a = __bfloat162float(got[i]), b = double(want[i]), e = a - b;
    diff += e * e;
    norm += b * b;
  }
  return std::sqrt(diff / norm);
}

double rel_l2_fp32(const std::vector<float>& a, const std::vector<float>& b) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double e = double(a[i]) - double(b[i]);
    diff += e * e;
    norm += double(b[i]) * double(b[i]);
  }
  return std::sqrt(diff / norm);
}

double vision_flops(std::span<const Span> spans, const Config& cfg) {
  double p = 0, sum_p2 = 0;
  for (const Span& s : spans) {
    const double ps = double(s.grid.h) * double(s.grid.w);
    p += ps;
    sum_p2 += ps * ps;
  }
  const double m = p / double(cfg.spatial_merge * cfg.spatial_merge);
  const double patch_f = 2.0 * p * cfg.vision_hidden * cfg.patch_cols();
  const double blk_gemm = 2.0 * p * cfg.vision_hidden * (3 * cfg.vision_hidden + cfg.vision_hidden + 2 * cfg.vision_ffn);
  const double blk_attn = 4.0 * sum_p2 * cfg.vision_hidden;
  const double merger_f = 2.0 * m * cfg.merged_cols() * (cfg.merged_cols() + cfg.hidden);
  return patch_f + cfg.vision_blocks * (blk_gemm + blk_attn) + 4.0 * merger_f;
}

void check_merger_gelu(cudaStream_t stream) {
  constexpr int n = 1024;
  std::vector<float> in(n);
  for (int i = 0; i < n; ++i) in[i] = -4.0f + 8.0f * float(i) / float(n - 1);
  test_gpu::DeviceBuf<float> d_buf(in);
  norm::gelu_exact(d_buf.ptr, n, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<float> got = d_buf.download();
  double max_abs = 0.0;
  for (int i = 0; i < n; ++i) {
    const double x = in[i];
    const double want = 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
    max_abs = std::max(max_abs, std::abs(double(got[i]) - want));
  }
  std::printf("merger gelu_exact: max_abs=%.3e (tanh approx differs by ~4.7e-4)\n", max_abs);
  check::require(max_abs <= 1e-5, "merger GELU is not exact erf (e.g. tanh approximation used)");
}

void run_case(const char* name, const Config& cfg, const Host& host, cudaStream_t stream) {
  const Safetensors dump(check::data(std::string("r3cap/") + name + "/text.safetensors"));
  const Safetensors oracle(check::data(std::string("R3-TE/oracle/") + name + ".safetensors"));

  std::vector<Frames> pics;
  std::vector<Span> spans;
  int total_patches = 0, total_merged = 0;
  for (int k = 0; k < 5; ++k) {
    pics.push_back(frames_of(dump, "pic" + std::to_string(k) + ".pixels", k == 0 ? 1 : 2));
    const auto g = check::read<std::int64_t>(dump, "vision" + std::to_string(k) + ".grid_thw");
    const Grid grid{int(g[1]), int(g[2])};
    const Picture p0{pics.back().rgb[0].data(), pics.back().h, pics.back().w};
    const Picture p1 = (k == 0) ? p0 : Picture{pics.back().rgb[1].data(), pics.back().h, pics.back().w};
    spans.push_back({p0, p1, grid});
    total_patches += grid.h * grid.w;
    total_merged += (grid.h * grid.w) / 4;
  }

  const std::size_t scratch_sz = vision_bytes(spans, cfg);
  std::byte *d_scratch = nullptr, *d_ring = nullptr;
  float* d_patches = nullptr;
  __nv_bfloat16 *d_merged = nullptr, *d_ds[3] = {};
  CUDA_CHECK(cudaMalloc(&d_scratch, scratch_sz));
  CUDA_CHECK(cudaMalloc(&d_patches, std::size_t(total_patches) * cfg.patch_cols() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ring, std::size_t(slots) * host.pieces.slot_bytes));
  CUDA_CHECK(cudaMalloc(&d_merged, std::size_t(total_merged) * cfg.hidden * sizeof(__nv_bfloat16)));
  for (int j = 0; j < 3; ++j)
    CUDA_CHECK(cudaMalloc(&d_ds[j], std::size_t(total_merged) * cfg.hidden * sizeof(__nv_bfloat16)));

  patchify(spans, cfg, d_scratch, d_patches, stream);
  std::vector<float> got_patches(std::size_t(total_patches) * cfg.patch_cols());
  CUDA_CHECK(cudaMemcpyAsync(got_patches.data(), d_patches, got_patches.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  double max_patch_abs = 0.0;
  std::size_t p_off = 0;
  for (int k = 0; k < 5; ++k) {
    const auto want = check::read<float>(dump, "vision" + std::to_string(k) + ".pixels");
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double d = std::abs(double(got_patches[p_off + i]) - double(want[i]));
      if (d > max_patch_abs) max_patch_abs = d;
    }
    p_off += want.size();
  }
  std::printf("%s patches: max_abs=%.6f (1/255/0.5=%.6f)\n", name, max_patch_abs, 1.0 / 255.0 / 0.5);
  check::require(max_patch_abs <= 0.012, std::string(name) + ": patchify max_abs exceeded 8-bit rounding bound");

  const VisionOut vout{d_merged, {d_ds[0], d_ds[1], d_ds[2], nullptr}};
  {
    Ring ring(host.pieces, slots, d_ring, stream);
    run_vision(ring, cfg, spans, d_scratch, vout, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  std::vector<__nv_bfloat16> got_merged(std::size_t(total_merged) * cfg.hidden);
  std::vector<__nv_bfloat16> got_ds[3];
  CUDA_CHECK(cudaMemcpy(got_merged.data(), d_merged, got_merged.size() * 2, cudaMemcpyDeviceToHost));
  for (int j = 0; j < 3; ++j) {
    got_ds[j].resize(std::size_t(total_merged) * cfg.hidden);
    CUDA_CHECK(cudaMemcpy(got_ds[j].data(), d_ds[j], got_ds[j].size() * 2, cudaMemcpyDeviceToHost));
  }

  double tot_ours_d = 0, tot_ref_d = 0, tot_n = 0;
  std::size_t m_off = 0;
  const char* const feat_names[4] = {"merged", "deepstack0", "deepstack1", "deepstack2"};
  for (int k = 0; k < 5; ++k) {
    const std::size_t m_rows = std::size_t(spans[k].grid.h * spans[k].grid.w) / 4;
    const std::size_t elems = m_rows * cfg.hidden;
    double pic_ours[4] = {}, pic_ref[4] = {};
    for (int f = 0; f < 4; ++f) {
      const std::string base_k = "vision" + std::to_string(k) + "." + feat_names[f];
      const auto want = check::read<float>(oracle, base_k + ".oracle");
      const auto ref = check::read<float>(dump, base_k);
      const __nv_bfloat16* got =
          (f == 0) ? got_merged.data() + m_off * cfg.hidden : got_ds[f - 1].data() + m_off * cfg.hidden;
      pic_ours[f] = rel_l2_slice(got, want, elems);
      pic_ref[f] = rel_l2_fp32(ref, want);
      for (std::size_t i = 0; i < elems; ++i) {
        const double a = __bfloat162float(got[i]), b = double(want[i]), r = double(ref[i]);
        tot_ours_d += (a - b) * (a - b);
        tot_ref_d += (r - b) * (r - b);
        tot_n += b * b;
      }
    }
    std::printf("%s pic%d (%zux%d): merged %.4f (ref %.4f) | ds0 %.4f (%.4f) | ds1 %.4f (%.4f) | ds2 %.4f (%.4f)\n",
                name, k, m_rows, cfg.hidden, pic_ours[0], pic_ref[0], pic_ours[1], pic_ref[1], pic_ours[2], pic_ref[2],
                pic_ours[3], pic_ref[3]);
    m_off += m_rows;
  }
  const double tot_ours = std::sqrt(tot_ours_d / tot_n);
  const double tot_ref = std::sqrt(tot_ref_d / tot_n);
  const double ref_bar = te_test::bar(name, "vision", "all");
  std::printf("%s vision total: ours to oracle %.5f | ref to oracle %.5f (json %.5f)\n", name, tot_ours, tot_ref, ref_bar);
  check::require(tot_ours <= ref_bar, std::string(name) + ": vision features farther from oracle than reference");

  if (std::string(name) == "crush-092mp") {
    const Pieces v_only{{host.pieces.copies[0], host.pieces.copies[1], host.pieces.copies[2]}, host.pieces.slot_bytes};
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    std::vector<double> ms;
    for (int iter = 0; iter < 6; ++iter) {
      Ring ring(v_only, slots, d_ring, stream);
      CUDA_CHECK(cudaEventRecord(t0, stream));
      run_vision(ring, cfg, spans, d_scratch, vout, stream);
      CUDA_CHECK(cudaEventRecord(t1, stream));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float elapsed = 0;
      CUDA_CHECK(cudaEventElapsedTime(&elapsed, t0, t1));
      if (iter > 0) ms.push_back(double(elapsed));
    }
    std::sort(ms.begin(), ms.end());
    const double flops = vision_flops(spans, cfg);
    const double tflops = flops / (ms[2] * 1e-3) / 1e12;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s vision time (%s): median %.2f ms (%.2f-%.2f ms) | %.2f TFLOP -> %.1f TFLOPS\n",
                name, prop.name, ms[2], ms[0], ms[4], flops / 1e12, tflops);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
  }

  CUDA_CHECK(cudaFree(d_scratch));
  CUDA_CHECK(cudaFree(d_patches));
  CUDA_CHECK(cudaFree(d_ring));
  CUDA_CHECK(cudaFree(d_merged));
  for (int j = 0; j < 3; ++j) CUDA_CHECK(cudaFree(d_ds[j]));
}

}  // namespace

int main() {
  return test_gpu::run("text_encoder_vision", [] {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check_merger_gelu(stream);
    const Safetensors checkpoint(te_test::checkpoint());
    const Config cfg = Config::load(checkpoint);
    const Host host = load(checkpoint, cfg);
    for (const char* name : te_test::cases) run_case(name, cfg, host, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
