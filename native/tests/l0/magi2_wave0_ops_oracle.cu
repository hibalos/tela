#include "common/l0_harness.h"
#include "core/capacity_host.h"
#include "kernels/common/convert.cuh"
#include "kernels/conv/conv1d.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/wan_vae/kernels/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using check::error_of;
using check::require;

__global__ void test_swiglu7_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, int count) {
  const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (i < count) out[i] = kernels::swiglu7_f32(gate[i], up[i]);
}

void test_swiglu7_oracle(cudaStream_t stream) {
  const std::vector<float> gate = {-100.f, -50.1f, -49.9f, -5.f, -1.f, 0.f, 1.f, 6.5f, 7.0f, 12.f, 50.f};
  const std::vector<float> up = {-20.f, -7.5f, -7.0f, -1.5f, 0.f, 1.f, 3.f, 7.0f, 7.5f, 25.f, -0.5f};
  const int n = int(gate.size());
  const DeviceArray<float> g_d(gate);
  const DeviceArray<float> u_d(up);
  auto out_d = DeviceArray<float>::guarded(static_cast<std::size_t>(n));

  out_d.poison_nan(stream);
  test_swiglu7_kernel<<<1, 32, 0, stream>>>(g_d.get(), u_d.get(), out_d.get(), n);
  CUDA_CHECK(cudaGetLastError());
  gpu::sync_download(stream);
  out_d.check_guards("swiglu7");
  const std::vector<float> got = out_d.download();

  std::vector<double> ref(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double xg = std::min(double(gate[i]), 7.0);
    const double xu = std::clamp(double(up[i]), -7.0, 7.0);
    const double sw = (xg < -50.0) ? 0.0 : (xg / (1.0 + std::exp(-1.702 * xg)));
    ref[static_cast<std::size_t>(i)] = sw * (xu + 1.0);
  }
  require(max_abs(got, ref) <= 1e-5, "swiglu7_f32 matches FP64 oracle");
}

void test_snake1d_inv_beta_oracle(Rng& rng, cudaStream_t stream) {
  for (int cols : {13, 64}) {
    constexpr int rows = 17;
    const std::size_t n = sz(rows, cols);
    const std::vector<float> x_h = randn(rng, n, 1.2);
    const std::vector<float> alpha_h = rand_uniform_vec(rng, sz(cols), 0.3, 3.0);
    const std::vector<float> inv_beta_h = rand_uniform_vec(rng, sz(cols), 0.2, 2.5);

    const DeviceArray<float> x_d(x_h);
    const DeviceArray<float> a_d(alpha_h);
    const DeviceArray<float> ib_d(inv_beta_h);
    auto y_d = DeviceArray<float>::guarded(n);

    const kernels::Seq1d x_seq{const_cast<float*>(x_d.get()), rows, cols, 0, 1};
    const kernels::Seq1d y_seq{y_d.get(), rows, cols, 0, 1};
    verify_graph_capture_parity(
        stream, [&] { kernels::snake1d(x_seq, a_d.get(), y_seq, stream, ib_d.get()); }, y_d, [] {});

    const std::vector<float> got = y_d.download();
    std::vector<double> ref(n);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        const std::size_t idx = sz(r, cols) + sz(c);
        const double s = std::sin(double(alpha_h[c]) * double(x_h[idx]));
        ref[idx] = double(x_h[idx]) + s * s * double(inv_beta_h[c]);
      }
    }
    require(rel_l2(got, ref) <= 1e-4 && max_abs(got, ref) <= 5e-4, "snake1d inv_beta matches FP64 oracle");
  }
}

void test_conv3d_replicate_last_frame_oracle(Rng& rng, cudaStream_t stream) {
  constexpr int frames_in = 3;
  constexpr int h = 8;
  constexpr int w = 8;
  constexpr int c_in = 16;
  constexpr int c_out = 16;
  const std::vector<__nv_bfloat16> x_h = randn_bf16(rng, sz(frames_in, h * w * c_in), 0.6);
  std::vector<__nv_bfloat16> w_h(sz(c_out, 3 * 3 * 3 * c_in), __float2bfloat16_rn(0.f));
  for (int oc = 0; oc < c_out; ++oc) {
    const std::size_t tap_idx = ((std::size_t(2) * c_out + static_cast<std::size_t>(oc)) * 9 + 4) * c_in +
                                static_cast<std::size_t>(oc);
    w_h[tap_idx] = __float2bfloat16_rn(1.0f);
  }

  const DeviceArray<__nv_bfloat16> x_d(x_h);
  const DeviceArray<__nv_bfloat16> w_d(w_h);
  auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(frames_in, h * w * c_out));

  conv::Conv3dParams params{};
  params.x = x_d.get();
  params.weight = w_d.get();
  params.out = out_d.get();
  params.frames = frames_in;
  params.frames_in = frames_in;
  params.h_in = h;
  params.w_in = w;
  params.h_out = h;
  params.w_out = w;
  params.c_in = c_in;
  params.c_out = c_out;
  params.kt = 3;
  params.stride = 1;
  params.pad_top = 1;
  params.pad_left = 1;
  params.pad_t = 1;
  params.pad_t_back = 1;
  params.replicate_last_frame = true;

  out_d.poison_nan(stream);
  conv::conv3d_bf16(params, stream);
  gpu::sync_download(stream);
  out_d.check_guards("conv3d_replicate_last_frame");
  const std::vector<__nv_bfloat16> got = out_d.download();

  const std::size_t frame_elems = sz(h, w * c_out);
  const __nv_bfloat16* tail_got = got.data() + sz(frames_in - 1) * frame_elems;
  const __nv_bfloat16* tail_in = x_h.data() + sz(frames_in - 1) * frame_elems;
  require(std::memcmp(tail_got, tail_in, frame_elems * sizeof(__nv_bfloat16)) == 0,
          "conv3d replicate_last_frame tail frame bit-exact");
}

void test_rms_norm_no_affine_3d_oracle(Rng& rng, cudaStream_t stream) {
  constexpr float eps = 1e-6f;
  for (int cols : {13, 64, 128, 384}) {
    constexpr int rows = 11;
    const std::vector<__nv_bfloat16> x_h = randn_bf16(rng, sz(rows, cols), 0.9);
    const DeviceArray<__nv_bfloat16> x_d(x_h);
    auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, cols));

    for (wan_vae::ops::NormAct act :
         {wan_vae::ops::NormAct::none, wan_vae::ops::NormAct::silu, wan_vae::ops::NormAct::relu}) {
      verify_graph_capture_parity(
          stream, [&] { wan_vae::ops::rms_norm_no_affine_3d(x_d.get(), out_d.get(), rows, cols, eps, act, stream); },
          out_d, [] {});
      const std::vector<__nv_bfloat16> got = out_d.download();

      std::vector<double> ref(sz(rows, cols));
      for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
          const double v = to_f64(x_h[sz(r, cols) + sz(c)]);
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / double(cols) + double(eps));
        for (int c = 0; c < cols; ++c) {
          double v = to_f64(x_h[sz(r, cols) + sz(c)]) * inv;
          if (act == wan_vae::ops::NormAct::silu) v = v / (1.0 + std::exp(-v));
          else if (act == wan_vae::ops::NormAct::relu) v = std::max(v, 0.0);
          ref[sz(r, cols) + sz(c)] = v;
        }
      }
      require(rel_l2(got, ref) <= 5e-3 && max_abs(got, ref) <= 3e-2, "rms_norm_no_affine_3d matches FP64 oracle");
    }
  }

  for (int cols : {13, 64}) {
    constexpr int rows = 4;
    const auto zero_d = DeviceArray<__nv_bfloat16>::zeroed(sz(rows, cols));
    auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, cols));
    out_d.poison_nan(stream);
    wan_vae::ops::rms_norm_no_affine_3d(zero_d.get(), out_d.get(), rows, cols, eps, wan_vae::ops::NormAct::none,
                                        stream);
    gpu::sync_download(stream);
    out_d.check_guards("rms_norm_no_affine_3d_zero");
    for (__nv_bfloat16 v : out_d.download()) {
      const float fv = __bfloat162float(v);
      require(std::isfinite(fv) && fv == 0.0f, "all-zero row must produce exact finite 0.0");
    }
    require(!error_of([&] {
              wan_vae::ops::rms_norm_no_affine_3d(zero_d.get(), out_d.get(), rows, cols, 0.0f,
                                                  wan_vae::ops::NormAct::none, stream);
            }).empty(),
            "eps == 0.0f must be rejected fail-closed");
    require(!error_of([&] {
              wan_vae::ops::rms_norm_no_affine_3d(zero_d.get(), out_d.get(), rows, cols, -1e-6f,
                                                  wan_vae::ops::NormAct::none, stream);
            }).empty(),
            "negative eps must be rejected fail-closed");
  }
}

}  // namespace

int main() {
  return run_gpu("magi2_wave0_ops_oracle", [] {
    VramScope vram;
    auto stream = gpu::Stream::create();
    Rng rng(0x57A9E0ULL);
    test_swiglu7_oracle(stream);
    test_snake1d_inv_beta_oracle(rng, stream);
    test_conv3d_replicate_last_frame_oracle(rng, stream);
    test_rms_norm_no_affine_3d_oracle(rng, stream);
    stream.reset();
    vram.check_clean("magi2_wave0_ops_oracle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}
