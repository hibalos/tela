#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "common/int8_oracle.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae.h"
#include "common/gpu_support.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::vae;
using test_gpu::DeviceBuf;
using test_gpu::sz;

void verify_add_scaled_f16(cudaStream_t stream, int dim) {
  constexpr int rows = 37;
  oracle::Random rng(20261214ULL + static_cast<std::uint64_t>(dim));
  std::vector<__half> hx(sz(rows, dim)), hy(sz(rows, dim));
  std::vector<float> hscale(sz(dim));
  for (auto& v : hx) v = __float2half_rn(float(rng.gaussian() * 1.5));
  for (auto& v : hy) v = __float2half_rn(float(rng.gaussian() * 1.5));
  for (auto& v : hscale) v = float(rng.gaussian() * 0.75);

  std::vector<double> ref(sz(rows, dim));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < dim; ++c)
      ref[sz(r, dim) + sz(c)] =
          double(__half2float(hx[sz(r, dim) + sz(c)])) +
          double(__half2float(hy[sz(r, dim) + sz(c)])) * double(hscale[sz(c)]);

  DeviceBuf<__half> dx(hx), dy(hy);
  DeviceBuf<float> ds(hscale);
  launch_add_scaled_f16(dx.ptr, dy.ptr, ds.ptr, rows, dim, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got = dx.download();
  const auto st = test_gpu::compare_parity(got.data(), ref.data(), ref.size(), true);
  std::printf("add_scaled_f16 (dim=%d): rel_l2=%.4e max_abs=%.4e\n", dim, st.rel_l2, st.max_abs);
  check::require(st.rel_l2 <= 1.0e-3 && st.max_abs <= 1.0e-2, "add_scaled_f16 failed FP64 oracle");
}

void verify_swiglu_f16(cudaStream_t stream, int ff_dim) {
  constexpr int rows = 29;
  oracle::Random rng(20261215ULL + static_cast<std::uint64_t>(ff_dim));
  std::vector<__half> hin(sz(rows, 2 * ff_dim));
  for (auto& v : hin) v = __float2half_rn(float(rng.gaussian() * 2.0));

  std::vector<double> ref(sz(rows, ff_dim));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < ff_dim; ++c) {
      const double g = double(__half2float(hin[sz(r, 2 * ff_dim) + sz(c)]));
      const double u = double(__half2float(hin[sz(r, 2 * ff_dim) + sz(ff_dim + c)]));
      ref[sz(r, ff_dim) + sz(c)] = (g / (1.0 + std::exp(-g))) * u;
    }
  }

  DeviceBuf<__half> din(hin), dout(sz(rows, ff_dim));
  launch_swiglu_f16(din.ptr, rows, ff_dim, dout.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got = dout.download();
  const auto st = test_gpu::compare_parity(got.data(), ref.data(), ref.size(), true);
  std::printf("swiglu_f16 (ff_dim=%d): rel_l2=%.4e max_abs=%.4e\n", ff_dim, st.rel_l2, st.max_abs);
  check::require(st.rel_l2 <= 2.0e-3 && st.max_abs <= 2.0e-2, "swiglu_f16 failed FP64 oracle");
}

struct ImageMetrics {
  double psnr = 0.0;
  double mae = 0.0;
  int max_diff = 0;
};

ImageMetrics compare_u8(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
  check::require(a.size() == b.size() && !a.empty(), "u8 size mismatch");
  double mse = 0.0, sad = 0.0;
  int md = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const int d = std::abs(int(a[i]) - int(b[i]));
    md = std::max(md, d);
    sad += double(d);
    mse += double(d * d);
  }
  mse /= double(a.size());
  const double psnr = mse == 0.0 ? 100.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
  return {psnr, sad / double(a.size()), md};
}

std::filesystem::path try_model_file(const char* rel) {
  try {
    const std::filesystem::path p = check::model(rel);
    return std::filesystem::exists(p) ? p : std::filesystem::path{};
  } catch (...) {
    return {};
  }
}

void verify_checkpoint_dtype_guards() {
  check::ScratchDir scratch("vae_dec_fp16_dtype_guards");
  auto write_stub = [&](const char* name, const char* dtype, std::size_t nbytes) {
    const std::filesystem::path dst = scratch.dir / name;
    const std::string hdr =
        std::string(R"({"decoder.transformer_blocks.0.attn.to_qkv.weight":{"dtype":")") + dtype +
        R"(","shape":[2,2],"data_offsets":[0,)" + std::to_string(nbytes) + "]}}";
    const std::uint64_t hlen = hdr.size();
    std::ofstream out(dst, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(hdr.data(), std::streamsize(hdr.size()));
    const std::vector<char> zeros(nbytes, 0);
    out.write(zeros.data(), std::streamsize(zeros.size()));
    return dst;
  };
  const std::filesystem::path i8_stub = write_stub("stub_i8.safetensors", "I8", 4);
  const std::filesystem::path f16_stub = write_stub("stub_f16.safetensors", "F16", 8);
  const std::filesystem::path u8_stub = write_stub("stub_u8.safetensors", "U8", 4);

  check::require(Decoder::is_float_checkpoint(Safetensors(f16_stub)) &&
                     !Decoder::is_float_checkpoint(Safetensors(i8_stub)) &&
                     !Decoder::is_float_checkpoint(Safetensors(u8_stub)),
                 "Decoder::is_float_checkpoint dtype classification");

  auto expect_throw = [](const std::filesystem::path& p, DecodePrecision prec, const char* needle) {
    try {
      (void)Decoder::load(p, prec);
    } catch (const std::runtime_error& e) {
      check::require(std::string(e.what()).find(needle) != std::string::npos,
                     std::string("unexpected error for ") + p.string() + ": " + e.what());
      return;
    }
    check::require(false, "expected Decoder::load to throw for " + p.string());
  };
  expect_throw(i8_stub, DecodePrecision::fp16, "quantized video VAE checkpoint");
  expect_throw(f16_stub, DecodePrecision::int8, "floating-point video VAE checkpoint");
  expect_throw(u8_stub, DecodePrecision::fp16, "unsupported video VAE checkpoint weight dtype");
  expect_throw(u8_stub, DecodePrecision::int8, "unsupported video VAE checkpoint weight dtype");
}

void verify_real_fp16_decoder(cudaStream_t stream) {
  const std::filesystem::path fp16_path = try_model_file("vae/minimax_h3_video_vae_fp16.safetensors");
  const std::filesystem::path int8_path = try_model_file("vae/minimax_h3_video_vae_int8_convrot.safetensors");
  if (fp16_path.empty() || int8_path.empty()) {
    std::printf("vae_dec_fp16: skipping real-checkpoint parity (models not found)\n");
    return;
  }

  constexpr int T = 7, H_lat = 24, W_lat = 24;
  oracle::Random rng(20261216ULL);
  std::vector<float> latent(sz(k_latent_channels * T, H_lat * W_lat));
  for (float& v : latent) v = float(rng.gaussian() * 0.6);

  auto dec_fp16 = Decoder::load(fp16_path, DecodePrecision::fp16);
  auto dec_i8_bf16 = Decoder::load(int8_path, DecodePrecision::int8_bf16);
  auto dec_i8 = Decoder::load(int8_path, DecodePrecision::int8);

  const std::size_t sb = std::max({dec_fp16->scratch_bytes(T, H_lat, W_lat),
                                   dec_i8_bf16->scratch_bytes(T, H_lat, W_lat),
                                   dec_i8->scratch_bytes(T, H_lat, W_lat)});
  Arena arena;
  arena.resize(sb);

  const auto out_fp16 = dec_fp16->decode(latent.data(), T, H_lat, W_lat, arena.at(0), sb, stream);
  const auto out_i8_bf16 = dec_i8_bf16->decode(latent.data(), T, H_lat, W_lat, arena.at(0), sb, stream);
  const auto out_i8 = dec_i8->decode(latent.data(), T, H_lat, W_lat, arena.at(0), sb, stream);

  dec_fp16->set_vram_budget(std::size_t(600) << 20);
  const std::size_t low_sb = dec_fp16->scratch_bytes(T, H_lat, W_lat);
  check::require(low_sb <= (std::size_t(600) << 20), "fp16 600 MiB streaming scratch exceeded 600 MiB");
  const auto out_fp16_stream = dec_fp16->decode(latent.data(), T, H_lat, W_lat, arena.at(0), low_sb, stream);

  const auto m_stream = compare_u8(out_fp16, out_fp16_stream);
  const auto m_i8_bf16 = compare_u8(out_i8_bf16, out_fp16);
  const auto m_i8 = compare_u8(out_i8, out_fp16);
  std::printf("vae_dec_fp16 resident vs 600MiB stream: PSNR=%.2f dB MAE=%.4f max_u8_diff=%d (low_sb=%.1f MiB)\n",
              m_stream.psnr, m_stream.mae, m_stream.max_diff, double(low_sb) / 1048576.0);
  std::printf("vae_dec_fp16 vs int8:bf16: PSNR=%.2f dB MAE=%.4f max_u8_diff=%d\n",
              m_i8_bf16.psnr, m_i8_bf16.mae, m_i8_bf16.max_diff);
  std::printf("vae_dec_fp16 vs int8     : PSNR=%.2f dB MAE=%.4f max_u8_diff=%d\n",
              m_i8.psnr, m_i8.mae, m_i8.max_diff);

  check::require(m_stream.psnr >= 58.0 && m_stream.mae <= 0.1 && m_stream.max_diff <= 2,
                 "fp16 streaming drifted from resident");
  check::require(m_i8_bf16.psnr >= 45.0, "int8:bf16 vs fp16 PSNR below bar");
  check::require(m_i8.psnr >= 35.0, "int8 vs fp16 PSNR below bar");
}

}

int main() {
  return test_gpu::run("vae_dec_fp16", [] {
    auto stream = gpu::Stream::create();
    verify_add_scaled_f16(stream, 1024);
    verify_add_scaled_f16(stream, 2048);
    verify_swiglu_f16(stream, 4096);
    verify_swiglu_f16(stream, 8192);
    verify_checkpoint_dtype_guards();
    verify_real_fp16_decoder(stream);
  });
}
