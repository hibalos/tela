#include "common/test_kernels.h"
#include "common/test_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors_cuda.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/common/quantize.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/hessian.h"
#include "common/gpu_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace tela;
using namespace tela::linear::hessian_gptq;
namespace hess = tela::model::hessian;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void load_layer_weight_dev(const Safetensors& ckpt, const std::string& prefix, const std::string& key_prefix,
                           float* d_out, int& n_out, int& k_out, cudaStream_t stream) {
  const std::string base = key_prefix + prefix;
  const std::string w_key = base + ".weight";
  const TensorView& wv = ckpt.at(w_key);
  check::require(wv.shape.size() == 2, w_key + ": expected 2D weight");
  n_out = static_cast<int>(wv.shape[0]);
  k_out = static_cast<int>(wv.shape[1]);
  const std::size_t elems = std::size_t(n_out) * k_out;

  if (wv.dtype == Dtype::i8) {
    const TensorView& sv = ckpt.at(base + ".weight_scale");
    bool convrot = false;
    if (ckpt.has(base + ".comfy_quant")) {
      const TensorView& cq = ckpt.at(base + ".comfy_quant");
      const std::string cq_str(reinterpret_cast<const char*>(cq.data), cq.bytes);
      convrot = cq_str.find("convrot") != std::string::npos && cq_str.find("true") != std::string::npos;
    }
    if (convrot && sv.dtype == Dtype::f32) {
      Arena tmp;
      const std::size_t code_bytes = round_up(wv.bytes, std::size_t(256));
      tmp.resize(code_bytes + round_up(sv.bytes, std::size_t(256)));
      auto* d_codes = tmp.at(0);
      auto* d_scale = reinterpret_cast<float*>(tmp.at(code_bytes));
      CUDA_CHECK(cudaMemcpyAsync(d_codes, wv.data, wv.bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_scale, sv.data, sv.bytes, cudaMemcpyHostToDevice, stream));
      linear::Weight w_in{};
      w_in.codes = d_codes;
      w_in.scale = d_scale;
      w_in.rows = n_out;
      w_in.cols = k_out;
      linear::int8::dequantize_weight(w_in, d_out, stream);
      gpu::sync_setup(stream);
      return;
    }
    std::vector<float> w(elems);
    const auto* raw = reinterpret_cast<const std::int8_t*>(wv.data);
    std::vector<float> sc(sv.bytes / (sv.dtype == Dtype::f32 ? 4 : 2));
    read_into(ckpt, base + ".weight_scale", sc.data(), sc.size());
    if (sc.size() == 1) {
      const float s = sc[0];
      for (std::size_t i = 0; i < elems; ++i) w[i] = static_cast<float>(raw[i]) * s;
    } else if (sc.size() == std::size_t(n_out)) {
      for (int r = 0; r < n_out; ++r) {
        const float s = sc[r];
        for (int c = 0; c < k_out; ++c)
          w[std::size_t(r) * k_out + c] = static_cast<float>(raw[std::size_t(r) * k_out + c]) * s;
      }
    } else {
      throw std::runtime_error(w_key + ": unexpected weight_scale count");
    }
    CUDA_CHECK(cudaMemcpyAsync(d_out, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  } else {
    std::vector<float> w(elems);
    read_into(ckpt, w_key, w.data(), elems);
    CUDA_CHECK(cudaMemcpyAsync(d_out, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

void unpack_upper_to_full_f64_host(const std::vector<float>& tri, int dim, std::vector<double>& full) {
  full.resize(std::size_t(dim) * dim);
  std::size_t off = 0;
  for (int r = 0; r < dim; ++r) {
    for (int c = r; c < dim; ++c) {
      const double v = static_cast<double>(tri[off++]);
      full[std::size_t(r) * dim + c] = v;
      full[std::size_t(c) * dim + r] = v;
    }
  }
}

void test_capture_and_av_scales(cudaStream_t stream) {
  const std::filesystem::path out_dir = check::scratch("hessian-capture-test");
  std::error_code ec;
  std::filesystem::remove_all(out_dir, ec);

  const int dim = 256;
  const int rows_v = 192;
  const int rows_a = 64;
  const int total_rows = rows_v + rows_a;

  hess::CaptureConfig cfg;
  cfg.out_dir = out_dir;
  cfg.layers = {hess::LayerSpec{.name = "blocks.0.attn.qkv_proj", .block = 0, .dim = dim}};
  cfg.reservoir_tokens = 64;
  cfg.save_safetensors = true;
  cfg.clips = 1;
  cfg.group_names = hess::av_group_names();
  cfg.max_dim = model::ffn;

  hess::Capture cap(cfg);
  check::require(cap.vram_bytes() < (1ull << 30), "capture VRAM must be < 1 GB");

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_x(std::size_t(total_rows) * dim);
  std::vector<double> ref_v_sq(dim, 0.0), ref_a_sq(dim, 0.0);
  for (int r = 0; r < total_rows; ++r) {
    const float scale = (r < rows_v) ? 1.0f : 3.5f;
    for (int c = 0; c < dim; ++c) {
      const __nv_bfloat16 b = __float2bfloat16_rn(dist(rng) * scale * (1.0f + 0.01f * float(c % 17)));
      h_x[std::size_t(r) * dim + c] = b;
      const double v = static_cast<double>(__bfloat162float(b));
      if (r < rows_v) ref_v_sq[c] += v * v;
      else ref_a_sq[c] += v * v;
    }
  }

  Arena dev_buf;
  dev_buf.resize(h_x.size() * sizeof(__nv_bfloat16));
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(dev_buf.at(0));
  CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  layout::Layout lay;
  lay.rows = total_rows;
  lay.segments = {
      layout::Segment{.begin = 0, .end = rows_v, .kind = layout::Kind::video},
      layout::Segment{.begin = rows_v, .end = total_rows, .kind = layout::Kind::audio},
  };

  hess::record_layout(cap, 0, d_x, 128, 0, lay, stream);
  hess::record_layout(cap, 0, d_x + std::size_t(128) * dim, total_rows - 128, 128, lay, stream);
  cap.finalize();

  const auto sv = cap.stats(0, int(hess::Modality::video));
  const auto sa = cap.stats(0, int(hess::Modality::audio));
  check::require(sv.tokens == std::uint64_t(rows_v), "video token count mismatch");
  check::require(sa.tokens == std::uint64_t(rows_a), "audio token count mismatch");
  check::require(sv.diag_rms_rel_err < 1e-4,
                 "video diag_rms_rel_err too high: " + std::to_string(sv.diag_rms_rel_err));
  check::require(sa.diag_rms_rel_err < 1e-4,
                 "audio diag_rms_rel_err too high: " + std::to_string(sa.diag_rms_rel_err));
  check::require(cap.reservoir_filled(0) == 64, "reservoir should hold 64 tokens");

  const auto v_man = hess::read_manifest(out_dir / "video");
  check::require(v_man.size() == 1 && v_man[0].dim == dim, "video manifest round-trip failed");
  const auto tri_v = hess::load_upper_tri(out_dir / "video", v_man[0]);
  std::vector<double> full_v;
  unpack_upper_to_full_f64_host(tri_v, dim, full_v);
  double max_diag_err = 0.0;
  for (int c = 0; c < dim; ++c) {
    const double h_rms = std::sqrt(std::max(full_v[std::size_t(c) * dim + c], 0.0));
    const double ref_rms = std::sqrt(ref_v_sq[c] / double(rows_v));
    max_diag_err = std::max(max_diag_err, std::fabs(h_rms - ref_rms) / std::max(ref_rms, 1e-7));
  }
  check::require(max_diag_err < 1e-4, "round-trip diag(H) vs FP64 x_rms err: " + std::to_string(max_diag_err));

  std::vector<double> diag_v(dim), diag_a(dim);
  for (int c = 0; c < dim; ++c) {
    diag_v[c] = ref_v_sq[c] / double(rows_v);
    diag_a[c] = ref_a_sq[c] / double(rows_a);
  }
  diag_a[0] = diag_v[0] * 100.0;
  const auto av_sc = hess::build_av_act_scales(diag_v, diag_a, 0.15f, 4.0f);
  const float rv0 = static_cast<float>(std::sqrt(diag_v[0]));
  const float rav0 = __bfloat162float(av_sc[0]);
  const float expected0 = std::sqrt(0.85f * rv0 * rv0 + 0.15f * (4.0f * rv0) * (4.0f * rv0));
  check::require(std::fabs(rav0 - expected0) / expected0 < 0.01f, "build_av_act_scales ratio_cap mismatch");

  {
    const std::filesystem::path reg_dir = out_dir / "regrouped";
    hess::CaptureConfig reg_cfg{
        .out_dir = reg_dir,
        .layers = {hess::LayerSpec{.name = "blocks.0.attn.qkv_proj", .block = 0, .dim = dim}},
        .reservoir_tokens = 32,
        .group_names = hess::av_group_names(),
        .max_dim = model::ffn};
    hess::Capture reg_cap(reg_cfg);
    std::vector<__nv_bfloat16> h_reg(std::size_t(total_rows) * dim);
    std::memcpy(h_reg.data(), h_x.data() + std::size_t(rows_v) * dim, std::size_t(rows_a) * dim * sizeof(__nv_bfloat16));
    std::memcpy(h_reg.data() + std::size_t(rows_a) * dim, h_x.data(), std::size_t(rows_v) * dim * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_reg.data(), h_reg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

    layout::Layout reg_lay;
    reg_lay.rows = total_rows;
    reg_lay.segments = {
        layout::Segment{.begin = 0, .end = rows_v, .kind = layout::Kind::video},
        layout::Segment{.begin = rows_v, .end = total_rows, .kind = layout::Kind::audio},
    };
    reg_lay.engine_row.resize(total_rows);
    for (int i = 0; i < rows_v; ++i) reg_lay.engine_row[i] = rows_a + i;
    for (int i = 0; i < rows_a; ++i) reg_lay.engine_row[rows_v + i] = i;

    hess::record_layout(reg_cap, 0, d_x, 96, 0, reg_lay, stream);
    hess::record_layout(reg_cap, 0, d_x + std::size_t(96) * dim, total_rows - 96, 96, reg_lay, stream);
    reg_cap.finalize();

    const auto rsv = reg_cap.stats(0, int(hess::Modality::video));
    const auto rsa = reg_cap.stats(0, int(hess::Modality::audio));
    check::require(rsv.tokens == std::uint64_t(rows_v) && rsa.tokens == std::uint64_t(rows_a),
                   "regrouped Ref2VA video/audio token count mismatch");
    const auto rv_man = hess::read_manifest(reg_dir / "video");
    const auto ra_man = hess::read_manifest(reg_dir / "audio");
    std::vector<double> rv_full, ra_full;
    unpack_upper_to_full_f64_host(hess::load_upper_tri(reg_dir / "video", rv_man[0]), dim, rv_full);
    unpack_upper_to_full_f64_host(hess::load_upper_tri(reg_dir / "audio", ra_man[0]), dim, ra_full);
    for (int c = 0; c < dim; ++c) {
      const double vh = std::sqrt(std::max(rv_full[std::size_t(c) * dim + c], 0.0));
      const double vr = std::sqrt(ref_v_sq[c] / double(rows_v));
      const double ah = std::sqrt(std::max(ra_full[std::size_t(c) * dim + c], 0.0));
      const double ar = std::sqrt(ref_a_sq[c] / double(rows_a));
      check::require(std::fabs(vh - vr) / std::max(vr, 1e-7) < 1e-4, "regrouped video H mismatch");
      check::require(std::fabs(ah - ar) / std::max(ar, 1e-7) < 1e-4, "regrouped audio H mismatch");
    }
  }

  {
    const auto dit_layers = model::default_dit_layers(model::block_count);
    hess::CaptureConfig full_cfg{.out_dir = out_dir / "vram_probe",
                                 .layers = dit_layers,
                                 .reservoir_tokens = 256,
                                 .group_names = hess::av_group_names(),
                                 .max_dim = model::ffn};
    hess::Capture full_cap(full_cfg);
    std::printf("[capture] 200-layer VRAM=%.2f MiB, diag_rms_rel_err(v)=%.2e, (a)=%.2e\n",
                double(full_cap.vram_bytes()) / (1024.0 * 1024.0), sv.diag_rms_rel_err, sa.diag_rms_rel_err);
    check::require(full_cap.vram_bytes() < (1ull << 30), "200-layer Capture VRAM must be < 1 GB");
  }
  std::filesystem::remove_all(out_dir, ec);
}

void test_cholesky_retry_and_real_block0(Engine& eng, const std::filesystem::path& hess_dir, cudaStream_t stream,
                                         nlohmann::json& report) {
  {
    const int k = 512;
    std::vector<double> h_indef(std::size_t(k) * k, 0.0);
    for (int i = 0; i < k; ++i) h_indef[std::size_t(i) * k + i] = (i == 0) ? -0.02 : 1.0;
    Arena buf;
    buf.resize(2 * std::size_t(k) * k * sizeof(double));
    auto* d_h = reinterpret_cast<double*>(buf.at(0));
    auto* d_l = d_h + std::size_t(k) * k;
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_indef.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    const CholeskyResult r = eng.cholesky_lower_f64(d_h, d_l, k, 0.01, stream);
    check::require(r.damping_used >= 0.029, "retry damping should have escalated above 0.01");
  }

  const auto manifest = hess::read_manifest(hess_dir);
  std::unordered_map<std::string, hess::LoadedEntry> by_name;
  for (const auto& e : manifest) by_name[e.name] = e;

  const std::array<std::string, 3> names = {
      "blocks.0.attn.qkv_proj",
      "blocks.0.attn.out_proj",
      "blocks.0.mlp.fc2",
  };

  Arena h_arena;
  h_arena.resize(3 * std::size_t(14336) * 14336 * sizeof(double));
  auto* d_h = reinterpret_cast<double*>(h_arena.at(0));
  auto* d_l = d_h + std::size_t(14336) * 14336;
  auto* d_inv = d_l + std::size_t(14336) * 14336;

  report["cholesky_real"] = nlohmann::json::array();
  for (const auto& name : names) {
    const auto& entry = by_name.at(name);
    const int k = entry.dim;
    const auto tri = hess::load_upper_tri(hess_dir, entry);
    std::vector<double> h_full;
    unpack_upper_to_full_f64_host(tri, k, h_full);
    double d_sum = 0.0;
    for (int i = 0; i < k; ++i) d_sum += std::max(h_full[std::size_t(i) * k + i], 0.0);
    const double d_mean = std::max(d_sum / double(k), 1e-12);
    std::vector<double> h_damped = h_full;
    for (int i = 0; i < k; ++i) h_damped[std::size_t(i) * k + i] += 0.01 * d_mean;

    CUDA_CHECK(cudaMemcpyAsync(d_h, h_full.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);

    const auto t0 = Clock::now();
    CholeskyResult ul_res = eng.cholesky_upper_ul_f64(d_h, d_l, k, 0.01, stream);
    eng.trtri_upper_f64(d_l, k, stream);
    gpu::sync_download(stream);
    const double chol_trtri_ms = elapsed_ms(t0);

    eng.cholesky_lower_f64(d_h, d_l, k, 0.01, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_damped.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    const double rel_chol = eng.residual_cholesky_lower_f64(d_h, d_l, k, stream);

    test_kernels::transpose_f64(d_l, d_inv, k, k, stream);
    eng.trtri_upper_f64(d_inv, k, stream);
    test_kernels::transpose_f64(d_inv, d_l, k, k, stream);
    eng.ozaki_gemm_f64(d_inv, k, d_l, k, d_h, k, k, k, k, 1.0, 0.0, true, false, stream);
    test_kernels::symmetrize_f64(d_h, k, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_l, h_damped.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    eng.ozaki_gemm_f64(d_l, k, d_h, k, d_inv, k, k, k, k, 1.0, 0.0, false, false, stream);
    const double rel_inv = test_kernels::frob_diff_eye_rel_f64(d_inv, k, stream);

    std::printf("[cholesky] %-24s K=%5d UL+trtri=%6.1f ms  rel_chol=%.2e  rel_inv=%.2e  damp=%.3g\n",
                name.c_str(), k, chol_trtri_ms, rel_chol, rel_inv, ul_res.damping_used);
    report["cholesky_real"].push_back({
        {"name", name},
        {"k", k},
        {"ul_trtri_ms", chol_trtri_ms},
        {"rel_chol", rel_chol},
        {"rel_inv", rel_inv},
    });
    check::require(rel_chol < 1e-6, name + ": Cholesky residual >= 1e-6 (" + std::to_string(rel_chol) + ")");
    check::require(rel_inv < 1e-6, name + ": H^-1 residual >= 1e-6 (" + std::to_string(rel_inv) + ")");
  }
}

void test_16layer_parity_and_nvfp4_and_av(Engine& eng, const std::filesystem::path& ckpt_path,
                                          const std::filesystem::path& act_path,
                                          const std::filesystem::path& hess_dir,
                                          const std::filesystem::path& audio_act_path, cudaStream_t stream,
                                          nlohmann::json& report) {
  Safetensors ckpt(ckpt_path);
  const std::string key_prefix =
      ckpt.has("model.diffusion_model.blocks.0.attn.qkv_proj.weight") ? "model.diffusion_model." : "";
  Safetensors act_f(act_path);
  const auto manifest = hess::read_manifest(hess_dir);
  std::unordered_map<std::string, hess::LoadedEntry> by_name;
  for (const auto& e : manifest) by_name[e.name] = e;

  const std::array<int, 4> blocks = {0, 15, 30, 49};
  const std::array<const char*, 4> kinds = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};

  Arena io_arena;
  io_arena.resize(std::size_t(28672) * 5376 * sizeof(float) + std::size_t(14336) * 14336 * sizeof(double) +
                  std::size_t(14336) * sizeof(__nv_bfloat16) + 4096);
  auto* d_w = reinterpret_cast<float*>(io_arena.at(0));
  auto* d_h = reinterpret_cast<double*>(io_arena.at(round_up(std::size_t(28672) * 5376 * sizeof(float), 256)));
  auto* d_xrms = reinterpret_cast<__nv_bfloat16*>(
      io_arena.at(round_up(std::size_t(28672) * 5376 * sizeof(float), 256) +
                  round_up(std::size_t(14336) * 14336 * sizeof(double), 256)));

  Int4Config int4_cfg;
  int4_cfg.rank = 32;
  int4_cfg.group_size = 256;
  int4_cfg.outer_iters = 3;
  int4_cfg.damping = 0.01;
  int4_cfg.group_actorder = true;
  int4_cfg.compute_baseline = false;

  Nvfp4Config nv_cfg;
  nv_cfg.rank = 0;
  nv_cfg.outer_iters = 1;
  nv_cfg.damping = 0.01;
  nv_cfg.use_smooth = false;
  nv_cfg.hadamard16 = false;
  nv_cfg.group_actorder = true;
  nv_cfg.compute_baseline = true;

  double int4_compute_ms = 0.0;
  double int4_err_sum = 0.0;
  double nv_rtn_sum = 0.0;
  double nv_gptq_sum = 0.0;
  double nv_rtn_sqnr_sum = 0.0;
  double nv_gptq_sqnr_sum = 0.0;
  double nv_compute_ms = 0.0;
  int count = 0;

  report["int4_16L"] = nlohmann::json::array();
  report["nvfp4_16L"] = nlohmann::json::array();

  for (int b : blocks) {
    for (const char* suf : kinds) {
      const std::string name = "blocks." + std::to_string(b) + "." + suf;
      int n = 0, k = 0;
      load_layer_weight_dev(ckpt, name, key_prefix, d_w, n, k, stream);
      const auto x_rms = read_as<__nv_bfloat16>(act_f, name);
      const auto tri = hess::load_upper_tri(hess_dir, by_name.at(name));
      std::vector<double> h_full;
      unpack_upper_to_full_f64_host(tri, k, h_full);

      CUDA_CHECK(cudaMemcpyAsync(d_h, h_full.data(), h_full.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_xrms, x_rms.data(), x_rms.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      gpu::sync_setup(stream);

      const auto t0 = Clock::now();
      const auto int4_out = eng.calibrate_int4_layer(d_w, d_xrms, d_h, n, k, int4_cfg, stream);
      const double dt_int4 = elapsed_ms(t0);
      int4_compute_ms += dt_int4;
      int4_err_sum += int4_out.final_rel_err;

      const auto t1 = Clock::now();
      const auto nv_out = eng.calibrate_nvfp4_layer(d_w, d_xrms, d_h, n, k, nv_cfg, stream);
      const double dt_nv = elapsed_ms(t1);
      nv_compute_ms += dt_nv;
      nv_rtn_sum += nv_out.baseline_rtn_rel_err;
      nv_gptq_sum += nv_out.final_rel_err;
      nv_rtn_sqnr_sum += nv_out.baseline_sqnr_db;
      nv_gptq_sqnr_sum += nv_out.final_sqnr_db;
      ++count;

      const double nv_red = (1.0 - nv_out.final_rel_err / nv_out.baseline_rtn_rel_err) * 100.0;
      const double nv_db_gain = nv_out.final_sqnr_db - nv_out.baseline_sqnr_db;
      std::printf("[%2d/16] %-24s INT4=%.5f (%5.0fms) | NVFP4 rtn=%.5f->gptq=%.5f (%+5.1f%%, %+.2fdB, %5.0fms)\n",
                  count, name.c_str(), int4_out.final_rel_err, dt_int4, nv_out.baseline_rtn_rel_err,
                  nv_out.final_rel_err, nv_red, nv_db_gain, dt_nv);

      nlohmann::json j_i4;
      j_i4["name"] = name;
      j_i4["n"] = n;
      j_i4["k"] = k;
      j_i4["final_rel_err"] = int4_out.final_rel_err;
      j_i4["iter_rel_errs"] = int4_out.iter_rel_errs;
      j_i4["ms"] = dt_int4;
      report["int4_16L"].push_back(std::move(j_i4));

      nlohmann::json j_nv;
      j_nv["name"] = name;
      j_nv["n"] = n;
      j_nv["k"] = k;
      j_nv["rtn_rel_err"] = nv_out.baseline_rtn_rel_err;
      j_nv["gptq_rel_err"] = nv_out.final_rel_err;
      j_nv["rtn_sqnr_db"] = nv_out.baseline_sqnr_db;
      j_nv["gptq_sqnr_db"] = nv_out.final_sqnr_db;
      j_nv["sqnr_gain_db"] = nv_db_gain;
      j_nv["err_reduction_pct"] = nv_red;
      j_nv["ms"] = dt_nv;
      report["nvfp4_16L"].push_back(std::move(j_nv));
    }
  }

  const double mean_int4_err = int4_err_sum / double(count);
  const double proj_200l_s = (int4_compute_ms / 1000.0) * (200.0 / double(count));
  const double mean_nv_rtn = nv_rtn_sum / double(count);
  const double mean_nv_gptq = nv_gptq_sum / double(count);
  const double mean_nv_red_pct = (1.0 - mean_nv_gptq / mean_nv_rtn) * 100.0;
  const double mean_nv_db_gain = (nv_gptq_sqnr_sum - nv_rtn_sqnr_sum) / double(count);

  std::printf("\n[SUMMARY 16L] INT4 mean_err=%.5f  16L=%.2fs  proj_200L=%.1fs\n", mean_int4_err,
              int4_compute_ms / 1000.0, proj_200l_s);
  std::printf("[SUMMARY 16L] NVFP4 mean_rtn=%.5f -> mean_gptq=%.5f (%.2f%% cut, %+.2f dB SQNR, 16L=%.2fs)\n",
              mean_nv_rtn, mean_nv_gptq, mean_nv_red_pct, mean_nv_db_gain, nv_compute_ms / 1000.0);

  report["summary"] = {
      {"int4_mean_rel_err", mean_int4_err},
      {"int4_16l_s", int4_compute_ms / 1000.0},
      {"int4_proj_200l_s", proj_200l_s},
      {"nvfp4_mean_rtn_rel_err", mean_nv_rtn},
      {"nvfp4_mean_gptq_rel_err", mean_nv_gptq},
      {"nvfp4_err_reduction_pct", mean_nv_red_pct},
      {"nvfp4_mean_sqnr_gain_db", mean_nv_db_gain},
      {"nvfp4_16l_s", nv_compute_ms / 1000.0},
  };

  check::require(mean_int4_err <= 0.0367, "INT4 mean error exceeds 0.0367: " + std::to_string(mean_int4_err));
  check::require(mean_int4_err <= 0.02637 * 1.005,
                 "INT4 mean error exceeds 1.005x Python 0.02637: " + std::to_string(mean_int4_err));
  check::require(proj_200l_s <= 60.0, "INT4 projected 200L time exceeds 60s: " + std::to_string(proj_200l_s));
  check::require(mean_nv_red_pct >= 25.0,
                 "NVFP4 Schur-Replay error reduction < 25%: " + std::to_string(mean_nv_red_pct));
  check::require(mean_nv_db_gain >= 1.2,
                 "NVFP4 Schur-Replay SQNR gain < +1.2 dB: " + std::to_string(mean_nv_db_gain));

  if (std::filesystem::exists(audio_act_path)) {
    Safetensors audio_f(audio_act_path);
    const std::string name = "blocks.49.mlp.fc2";
    int n = 0, k = 0;
    load_layer_weight_dev(ckpt, name, key_prefix, d_w, n, k, stream);
    std::vector<float> w(std::size_t(n) * k);
    CUDA_CHECK(cudaMemcpyAsync(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    const auto x_v = read_as<__nv_bfloat16>(act_f, name);
    const auto x_a = read_as<__nv_bfloat16>(audio_f, name);
    const auto tri_v = hess::load_upper_tri(hess_dir, by_name.at(name));
    std::vector<double> h_v;
    unpack_upper_to_full_f64_host(tri_v, k, h_v);

    std::vector<double> ratio(k), diag_v(k), diag_a(k);
    for (int i = 0; i < k; ++i) {
      diag_v[i] = std::max(h_v[std::size_t(i) * k + i], 1e-10);
      const double ra = std::max(double(__bfloat162float(x_a[i])), 1e-5);
      diag_a[i] = ra * ra;
      ratio[i] = ra / std::sqrt(diag_v[i]);
    }
    std::vector<double> h_a(std::size_t(k) * k);
    for (int r = 0; r < k; ++r) {
      for (int c = 0; c < k; ++c) {
        h_a[std::size_t(r) * k + c] = h_v[std::size_t(r) * k + c] * ratio[r] * ratio[c];
      }
    }
    std::vector<double> h_bal;
    hess::blend_audio_video_hessian_f64(h_v, h_a, k, 0.15, h_bal, false);
    const auto av_scales = hess::build_av_act_scales(diag_v, diag_a, 0.15f, 4.0f);

    CUDA_CHECK(cudaMemcpyAsync(d_xrms, x_v.data(), x_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_v.data(), h_v.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);

    auto eval_audio_err = [&](const Int4LayerOut& q_out) {
      std::vector<double> w_hat(std::size_t(n) * k, 0.0);
      const int ng = k / 256;
      const double inv_sqrt_g = 1.0 / std::sqrt(256.0);
      std::vector<double> buf(256);
      for (int r = 0; r < n; ++r) {
        for (int g = 0; g < ng; ++g) {
          const double sf = static_cast<double>(__half2float(q_out.w_scale[std::size_t(r) * ng + g]));
          for (int j = 0; j < 256; j += 2) {
            const std::uint8_t byte = q_out.q_weight[std::size_t(r) * (k / 2) + (g * 256 + j) / 2];
            int lo = int(byte & 0xFu);
            int hi = int((byte >> 4) & 0xFu);
            if (lo >= 8) lo -= 16;
            if (hi >= 8) hi -= 16;
            buf[j] = double(lo) * sf;
            buf[j + 1] = double(hi) * sf;
          }
          for (int s = 1; s < 256; s <<= 1) {
            for (int i = 0; i < 256; i += 2 * s) {
              for (int j = 0; j < s; ++j) {
                const double a = buf[i + j], b = buf[i + j + s];
                buf[i + j] = a + b;
                buf[i + j + s] = a - b;
              }
            }
          }
          for (int j = 0; j < 256; ++j) w_hat[std::size_t(r) * k + g * 256 + j] = buf[j] * inv_sqrt_g;
        }
      }
      for (int r = 0; r < n; ++r) {
        for (int rk = 0; rk < 32; ++rk) {
          const double u = static_cast<double>(__bfloat162float(q_out.lora_up[std::size_t(r) * 32 + rk]));
          for (int c = 0; c < k; ++c) {
            const double d = static_cast<double>(__bfloat162float(q_out.lora_down[std::size_t(rk) * k + c]));
            w_hat[std::size_t(r) * k + c] += u * d;
          }
        }
      }
      double num = 0.0, den = 0.0;
      for (int c = 0; c < k; ++c) {
        const double sc = static_cast<double>(__bfloat162float(q_out.smooth_scale[c]));
        const double ha_diag = diag_a[c];
        for (int r = 0; r < n; ++r) {
          const double wr = double(w[std::size_t(r) * k + c]);
          const double wh = w_hat[std::size_t(r) * k + c] / sc;
          const double diff = wr - wh;
          num += diff * diff * ha_diag;
          den += wr * wr * ha_diag;
        }
      }
      return std::sqrt(num / std::max(den, 1e-12));
    };

    const auto vid_only = eng.calibrate_int4_layer(d_w, d_xrms, d_h, n, k, int4_cfg, stream);
    const double err_a_vidonly = eval_audio_err(vid_only);

    CUDA_CHECK(cudaMemcpyAsync(d_xrms, av_scales.data(), av_scales.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_bal.data(), h_bal.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    const auto av_bal = eng.calibrate_int4_layer(d_w, d_xrms, d_h, n, k, int4_cfg, stream);
    const double err_a_bal = eval_audio_err(av_bal);
    const double audio_cut_pct = (1.0 - err_a_bal / err_a_vidonly) * 100.0;
    std::printf("[AV-BAL] %s audio_err: vid_only=%.5f -> av_bal(lam=0.15)=%.5f (%.2f%% cut)\n",
                name.c_str(), err_a_vidonly, err_a_bal, audio_cut_pct);
    report["audio_balance"] = {
        {"layer", name},
        {"audio_err_vidonly", err_a_vidonly},
        {"audio_err_avbal", err_a_bal},
        {"audio_cut_pct", audio_cut_pct},
    };
    check::require(audio_cut_pct >= 20.0, "AV-BAL audio error reduction < 20%: " + std::to_string(audio_cut_pct));
  }

  {
    const std::string name = "blocks.0.attn.qkv_proj";
    int n = 0, k = 0;
    load_layer_weight_dev(ckpt, name, key_prefix, d_w, n, k, stream);
    const auto x_rms = read_as<__nv_bfloat16>(act_f, name);
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int m_cal = 128;
    std::vector<__nv_bfloat16> x_cal(std::size_t(m_cal) * k);
    for (int r = 0; r < m_cal; ++r) {
      for (int c = 0; c < k; ++c) {
        x_cal[std::size_t(r) * k + c] = __float2bfloat16_rn(dist(rng) * __bfloat162float(x_rms[c]));
      }
    }
    Arena cal_arena;
    cal_arena.resize(x_cal.size() * sizeof(__nv_bfloat16));
    auto* d_xcal = reinterpret_cast<__nv_bfloat16*>(cal_arena.at(0));
    CUDA_CHECK(cudaMemcpyAsync(d_xrms, x_rms.data(), x_rms.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_xcal, x_cal.data(), x_cal.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    const std::array<float, 5> alphas = {0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    const auto ares = eng.search_smooth_alpha(d_w, d_xrms, d_xcal, m_cal, 0, 0.0f, n, k, ActQuant::int8_h256, alphas,
                                              0.125f, 16.0f, stream);
    std::printf("[ALPHA-SEARCH] %s best_alpha=%.2f best_rel_mse=%.6f (mse@0.5=%.6f)\n",
                name.c_str(), ares.best_alpha, ares.best_rel_mse, ares.rel_mses[2]);
    check::require(std::isfinite(ares.best_rel_mse) && ares.best_rel_mse <= ares.rel_mses[2] + 1e-12,
                   "alpha search failed");
    nlohmann::json j_as;
    j_as["layer"] = name;
    j_as["best_alpha"] = ares.best_alpha;
    j_as["best_rel_mse"] = ares.best_rel_mse;
    j_as["alphas"] = ares.alphas;
    j_as["rel_mses"] = ares.rel_mses;
    report["alpha_search"] = std::move(j_as);
  }
}

void hadamard_inplace_f64(double* row, int k, int grp) {
  const double inv_sqrt = 1.0 / std::sqrt(double(grp));
  for (int c0 = 0; c0 < k; c0 += grp) {
    for (int s = 1; s < grp; s <<= 1) {
      for (int i = 0; i < grp; i += 2 * s) {
        for (int j = 0; j < s; ++j) {
          const double a = row[c0 + i + j], b = row[c0 + i + j + s];
          row[c0 + i + j] = a + b;
          row[c0 + i + j + s] = a - b;
        }
      }
    }
    for (int j = 0; j < grp; ++j) row[c0 + j] *= inv_sqrt;
  }
}

void test_fp64_gptq_oracle(cudaStream_t stream) {
  const int k = 256;
  Engine eng(64, k, 16);

  Arena buf;
  const std::size_t w_bytes = round_up(std::size_t(64) * k * sizeof(float), std::size_t(256));
  const std::size_t h_bytes = round_up(std::size_t(k) * k * sizeof(double), std::size_t(256));
  const std::size_t x_bytes = round_up(std::size_t(k) * sizeof(__nv_bfloat16), std::size_t(256));
  buf.resize(w_bytes + h_bytes + h_bytes + x_bytes);
  auto* d_w = reinterpret_cast<float*>(buf.at(0));
  auto* d_h = reinterpret_cast<double*>(buf.at(w_bytes));
  auto* d_l = reinterpret_cast<double*>(buf.at(w_bytes + h_bytes));
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(buf.at(w_bytes + 2 * h_bytes));

  {
    std::vector<double> h_ill(std::size_t(k) * k, 0.0);
    for (int i = 0; i < k; ++i) {
      h_ill[std::size_t(i) * k + i] = (i < 4) ? -1e-4 : (1.0 + 0.01 * double(i));
      if (i + 1 < k) {
        h_ill[std::size_t(i) * k + (i + 1)] = 0.25;
        h_ill[std::size_t(i + 1) * k + i] = 0.25;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_ill.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    const CholeskyResult r0 = eng.cholesky_lower_f64(d_h, d_l, k, 0.0, stream);
    check::require(r0.damping_used > 0.0, "zero-base ill-conditioned Hessian must escalate damping");
    double d_sum = 0.0;
    for (int i = 0; i < k; ++i) d_sum += std::max(h_ill[std::size_t(i) * k + i], 0.0);
    const double d_mean = std::max(d_sum / double(k), 1e-12);
    for (int i = 0; i < k; ++i) h_ill[std::size_t(i) * k + i] += r0.damping_used * d_mean;
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_ill.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    const double rel_chol = eng.residual_cholesky_lower_f64(d_h, d_l, k, stream);
    check::require(rel_chol < 1e-6, "zero-base escalated Cholesky residual too high: " + std::to_string(rel_chol));
  }

  for (const int grp : {64, 128, 256}) {
    for (const int n : {7, 17, 64}) {
      std::mt19937 rng(static_cast<std::uint32_t>(grp * 1000 + n));
      std::normal_distribution<float> dist(0.0f, 1.0f);
      std::vector<float> w(std::size_t(n) * k);
      for (auto& v : w) v = dist(rng) * 0.08f;
      std::vector<__nv_bfloat16> xrms(k);
      std::vector<double> col_s(k);
      for (int c = 0; c < k; ++c) {
        col_s[c] = (c % 16 == 0) ? 4.0 : (0.5 + 0.01 * double(c % 19));
        xrms[c] = __float2bfloat16_rn(static_cast<float>(col_s[c]));
      }
      std::vector<double> h(std::size_t(k) * k, 0.0);
      for (int i = 0; i < k; ++i) {
        h[std::size_t(i) * k + i] = col_s[i] * col_s[i];
        if (i + 1 < k) {
          const double cov = 0.25 * col_s[i] * col_s[i + 1];
          h[std::size_t(i) * k + (i + 1)] = cov;
          h[std::size_t(i + 1) * k + i] = cov;
        }
      }

      CUDA_CHECK(cudaMemcpyAsync(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_h, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_x, xrms.data(), xrms.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      gpu::sync_setup(stream);

      Int4Config cfg;
      cfg.rank = 0;
      cfg.group_size = grp;
      cfg.outer_iters = 1;
      cfg.damping = 0.01;
      cfg.smooth_alpha = 0.5f;
      cfg.group_actorder = false;
      cfg.compute_baseline = true;
      cfg.clip_ratios = {1.0f};

      const auto out = eng.calibrate_int4_layer(d_w, d_x, d_h, n, k, cfg, stream);
      const int ng = k / grp;
      check::require(out.q_weight.size() == std::size_t(n) * (k / 2), "q_weight size mismatch");
      check::require(out.w_scale.size() == std::size_t(n) * ng, "w_scale size mismatch");
      check::require(out.smooth_scale.size() == std::size_t(k), "smooth_scale size mismatch");

      std::vector<double> s_f64(k);
      for (int c = 0; c < k; ++c) {
        s_f64[c] = double(__bfloat162float(out.smooth_scale[c]));
        check::require(std::isfinite(s_f64[c]) && s_f64[c] > 0.0, "smooth_scale must be finite positive");
      }

      std::vector<double> hs(std::size_t(k) * k, 0.0);
      double d_sum = 0.0;
      for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) hs[std::size_t(i) * k + j] = h[std::size_t(i) * k + j] / (s_f64[i] * s_f64[j]);
        d_sum += std::max(hs[std::size_t(i) * k + i], 0.0);
      }
      const double d_mean = std::max(d_sum / double(k), 1e-12);
      for (int i = 0; i < k; ++i) hs[std::size_t(i) * k + i] += cfg.damping * d_mean;

      for (int r = 0; r < k; ++r) hadamard_inplace_f64(hs.data() + std::size_t(r) * k, k, grp);
      std::vector<double> hs_t(std::size_t(k) * k);
      for (int r = 0; r < k; ++r)
        for (int c = 0; c < k; ++c) hs_t[std::size_t(c) * k + r] = hs[std::size_t(r) * k + c];
      for (int r = 0; r < k; ++r) hadamard_inplace_f64(hs_t.data() + std::size_t(r) * k, k, grp);
      for (int r = 0; r < k; ++r)
        for (int c = 0; c < k; ++c) hs[std::size_t(r) * k + c] = hs_t[std::size_t(c) * k + r];

      std::vector<double> u(std::size_t(k) * k, 0.0);
      for (int i = k - 1; i >= 0; --i) {
        double diag = hs[std::size_t(i) * k + i];
        for (int m = i + 1; m < k; ++m) diag -= u[std::size_t(i) * k + m] * u[std::size_t(i) * k + m];
        check::require(diag > 0.0, "FP64 UL Cholesky diagonal must be positive");
        u[std::size_t(i) * k + i] = std::sqrt(diag);
        for (int r = 0; r < i; ++r) {
          double val = hs[std::size_t(r) * k + i];
          for (int m = i + 1; m < k; ++m) val -= u[std::size_t(r) * k + m] * u[std::size_t(i) * k + m];
          u[std::size_t(r) * k + i] = val / u[std::size_t(i) * k + i];
        }
      }
      std::vector<double> hinv(std::size_t(k) * k, 0.0);
      for (int i = k - 1; i >= 0; --i) {
        hinv[std::size_t(i) * k + i] = 1.0 / u[std::size_t(i) * k + i];
        for (int c = i + 1; c < k; ++c) {
          double sum = 0.0;
          for (int m = i + 1; m <= c; ++m) sum += u[std::size_t(i) * k + m] * hinv[std::size_t(m) * k + c];
          hinv[std::size_t(i) * k + c] = -sum / u[std::size_t(i) * k + i];
        }
      }

      std::vector<double> w_rot(std::size_t(n) * k);
      for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) w_rot[std::size_t(r) * k + c] = double(w[std::size_t(r) * k + c]) * s_f64[c];
        hadamard_inplace_f64(w_rot.data() + std::size_t(r) * k, k, grp);
      }

      std::vector<double> w_work = w_rot;
      std::vector<double> dq_ref(std::size_t(n) * k, 0.0);
      for (int g = 0; g < ng; ++g) {
        const int c0 = g * grp;
        const int c1 = c0 + grp;
        std::vector<double> err_blk(std::size_t(n) * grp, 0.0);
        for (int r = 0; r < n; ++r) {
          double pmax = 0.0, nmax = 0.0;
          for (int j = 0; j < grp; ++j) {
            const double v = w_work[std::size_t(r) * k + c0 + j];
            pmax = std::max(pmax, v);
            nmax = std::max(nmax, -v);
          }
          const float base_s = static_cast<float>(std::max(pmax / 7.0, nmax / 8.0));
          const __half sh = __float2half_rn(std::min(std::max(base_s, 1e-7f), 65504.0f));
          const double sf = double(__half2float(sh));
          for (int j = 0; j < grp; ++j) {
            const double v = w_work[std::size_t(r) * k + c0 + j];
            const double q = std::clamp(std::nearbyint(v / sf), -8.0, 7.0);
            const double dq = q * sf;
            const double ej = (v - dq) / hinv[std::size_t(c0 + j) * k + (c0 + j)];
            dq_ref[std::size_t(r) * k + c0 + j] = dq;
            err_blk[std::size_t(r) * grp + j] = ej;
            for (int c = j + 1; c < grp; ++c)
              w_work[std::size_t(r) * k + c0 + c] -= ej * hinv[std::size_t(c0 + j) * k + (c0 + c)];
          }
        }
        if (c1 < k) {
          for (int r = 0; r < n; ++r)
            for (int c = c1; c < k; ++c) {
              double sum = 0.0;
              for (int j = 0; j < grp; ++j)
                sum += err_blk[std::size_t(r) * grp + j] * hinv[std::size_t(c0 + j) * k + c];
              w_work[std::size_t(r) * k + c] -= sum;
            }
        }
      }

      std::vector<double> dq_gpu(std::size_t(n) * k, 0.0);
      for (int r = 0; r < n; ++r) {
        for (int g = 0; g < ng; ++g) {
          const double sf = double(__half2float(out.w_scale[std::size_t(r) * ng + g]));
          for (int j = 0; j < grp; j += 2) {
            const std::uint8_t byte = out.q_weight[std::size_t(r) * (k / 2) + (g * grp + j) / 2];
            int lo = int(byte & 0xFu), hi = int((byte >> 4) & 0xFu);
            if (lo >= 8) lo -= 16;
            if (hi >= 8) hi -= 16;
            dq_gpu[std::size_t(r) * k + g * grp + j] = double(lo) * sf;
            dq_gpu[std::size_t(r) * k + g * grp + j + 1] = double(hi) * sf;
          }
        }
      }

      double diff_sq = 0.0, ref_sq = 0.0, gpu_sq = 0.0;
      for (std::size_t i = 0; i < dq_ref.size(); ++i) {
        const double d = dq_gpu[i] - dq_ref[i];
        diff_sq += d * d;
        ref_sq += dq_ref[i] * dq_ref[i];
        gpu_sq += dq_gpu[i] * dq_gpu[i];
      }
      const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
      const double rms_ratio = std::sqrt(gpu_sq / std::max(ref_sq, 1e-12));

      double err_num = 0.0, err_den = 0.0;
      for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
          double du = 0.0, wu = 0.0;
          for (int m = 0; m <= c; ++m) {
            const double umc = u[std::size_t(m) * k + c];
            du += (w_rot[std::size_t(r) * k + m] - dq_gpu[std::size_t(r) * k + m]) * umc;
            wu += w_rot[std::size_t(r) * k + m] * umc;
          }
          err_num += du * du;
          err_den += wu * wu;
        }
      }
      const double oracle_err = std::sqrt(err_num / std::max(err_den, 1e-12));
      std::printf("  [gptq-oracle g=%-3d n=%-2d] rel_l2=%.3e rms_ratio=%.4f err=%.5f (oracle=%.5f) rtn=%.5f\n", grp, n,
                  rel, rms_ratio, out.final_rel_err, oracle_err, out.baseline_rtn_rel_err);
      check::require(rel < 2.5e-2, "FP64 GPTQ oracle mismatch at g=" + std::to_string(grp) + " n=" + std::to_string(n) +
                                       ": rel_l2=" + std::to_string(rel));
      check::require(rms_ratio >= 0.97 && rms_ratio <= 1.03, "FP64 GPTQ oracle rms_ratio out of bounds");
      check::require(std::fabs(out.final_rel_err - oracle_err) < 2.0e-3,
                     "reported final_rel_err disagrees with FP64 Hessian-weighted error");
      check::require(out.final_rel_err < out.baseline_rtn_rel_err,
                     "GPTQ must strictly beat RTN at g=" + std::to_string(grp) + " n=" + std::to_string(n));
    }
  }
}

void test_synthetic_engine_and_guards(cudaStream_t stream) {
  const int n = 512, k = 512;
  Engine eng(n, k, 32);

  Arena buf;
  const std::size_t w_bytes = round_up(std::size_t(n) * k * sizeof(float), std::size_t(256));
  const std::size_t h_bytes = round_up(std::size_t(k) * k * sizeof(double), std::size_t(256));
  const std::size_t l_bytes = h_bytes;
  const std::size_t x_bytes = round_up(std::size_t(k) * sizeof(__nv_bfloat16), std::size_t(256));
  buf.resize(w_bytes + h_bytes + l_bytes + x_bytes);
  auto* d_w = reinterpret_cast<float*>(buf.at(0));
  auto* d_h = reinterpret_cast<double*>(buf.at(w_bytes));
  auto* d_l = reinterpret_cast<double*>(buf.at(w_bytes + h_bytes));
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(buf.at(w_bytes + h_bytes + l_bytes));

  {
    std::vector<double> h_indef(std::size_t(k) * k, 0.0);
    for (int i = 0; i < k; ++i) h_indef[std::size_t(i) * k + i] = (i == 0) ? -0.02 : 1.0;
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_indef.data(), std::size_t(k) * k * sizeof(double), cudaMemcpyHostToDevice, stream));
    const CholeskyResult r = eng.cholesky_lower_f64(d_h, d_l, k, 0.01, stream);
    check::require(r.damping_used >= 0.029, "cholesky retry damping must escalate above 0.01");
    const CholeskyResult r0 = eng.cholesky_lower_f64(d_h, d_l, k, 0.0, stream);
    check::require(r0.damping_used >= 0.049, "zero-base cholesky fallback must escalate past BF16-Gram rounding noise");
  }

  std::mt19937 rng(123);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> w(std::size_t(n) * k);
  std::vector<__nv_bfloat16> xrms(k);
  std::vector<double> col_s(k);
  for (auto& v : w) v = dist(rng) * 0.05f;
  for (int c = 0; c < k; ++c) {
    const double s = (c < 16) ? 35.0 : ((c < 64) ? 2.0 : 0.05);
    col_s[c] = s;
    xrms[c] = __float2bfloat16_rn(static_cast<float>(s));
  }
  std::vector<double> h(std::size_t(k) * k, 0.0);
  for (int i = 0; i < k; ++i) {
    h[std::size_t(i) * k + i] = col_s[i] * col_s[i];
    if (i + 1 < k) {
      const double cov = 0.35 * col_s[i] * col_s[i + 1];
      h[std::size_t(i) * k + (i + 1)] = cov;
      h[std::size_t(i + 1) * k + i] = cov;
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_x, xrms.data(), xrms.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  Int4Config icfg;
  icfg.rank = 16;
  icfg.outer_iters = 2;
  const auto iout = eng.calibrate_int4_layer(d_w, d_x, d_h, n, k, icfg, stream);
  check::require(std::isfinite(iout.final_rel_err) && iout.final_rel_err < iout.baseline_rtn_rel_err,
                 "synthetic INT4 Full-Hessian GPTQ must beat RTN");

  Nvfp4Config ncfg;
  ncfg.rank = 16;
  ncfg.outer_iters = 2;
  ncfg.use_smooth = true;
  ncfg.smooth_alpha = 0.5f;
  const auto nout = eng.calibrate_nvfp4_layer(d_w, d_x, d_h, n, k, ncfg, stream);
  check::require(std::isfinite(nout.final_rel_err) && nout.final_rel_err < nout.baseline_rtn_rel_err,
                 "synthetic NVFP4 Schur-Replay GPTQ must beat 4/6 RTN");

  Int4Config bad_grp = icfg;
  bad_grp.group_size = 96;
  check::require(!check::error_of([&] { eng.calibrate_int4_layer(d_w, d_x, d_h, n, k, bad_grp, stream); }).empty(),
                 "unsupported group_size=96 must throw");
  Int4Config bad_rank = icfg;
  bad_rank.rank = 64;
  check::require(!check::error_of([&] { eng.calibrate_int4_layer(d_w, d_x, d_h, n, k, bad_rank, stream); }).empty(),
                 "rank > max_rank must throw");
  check::require(!check::error_of([&] { eng.calibrate_nvfp4_layer(d_w, nullptr, d_h, n, k, ncfg, stream); }).empty(),
                 "NVFP4 use_smooth with null x_rms must throw");
  check::require(!check::error_of([&] { hess::read_manifest(check::scratch("no_such_hessian_dir")); }).empty(),
                 "missing manifest.json must throw");
}

void test_stratified_reservoir_and_oob_guard(cudaStream_t stream) {
  const std::filesystem::path out_dir = check::scratch("hessian-stratified-oob-test");
  std::error_code ec;
  std::filesystem::remove_all(out_dir, ec);

  constexpr int dim = 256;
  constexpr int rows_v = 65536;
  constexpr int rows_a = 512;
  constexpr int chunks = 4;
  constexpr int chunk_v = rows_v / chunks;
  constexpr int chunk_a = rows_a / chunks;
  constexpr int chunk_rows = chunk_v + chunk_a;

  hess::CaptureConfig cfg;
  cfg.out_dir = out_dir;
  cfg.layers = {hess::LayerSpec{.name = "blocks.0.attn.qkv_proj", .block = 0, .dim = dim}};
  cfg.reservoir_tokens = 256;
  cfg.save_safetensors = true;
  cfg.clips = 1;
  cfg.group_names = hess::av_group_names();
  cfg.max_dim = dim;
  cfg.scales_filename = "h3-act-scales.safetensors";

  hess::Capture cap(cfg);
  std::vector<__nv_bfloat16> h_chunk(std::size_t(chunk_rows) * dim);
  for (int r = 0; r < chunk_v; ++r) {
    for (int c = 0; c < dim; ++c) {
      const float v = (c == 0) ? 2.0f : (0.5f + 0.01f * float((r + c) % 13));
      h_chunk[std::size_t(r) * dim + c] = __float2bfloat16_rn(v);
    }
  }
  for (int r = 0; r < chunk_a; ++r) {
    for (int c = 0; c < dim; ++c) {
      const float v = (c == 0) ? -10.0f : -(1.0f + 0.02f * float((r + c) % 11));
      h_chunk[std::size_t(chunk_v + r) * dim + c] = __float2bfloat16_rn(v);
    }
  }

  Arena dev_buf;
  dev_buf.resize(h_chunk.size() * sizeof(__nv_bfloat16));
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(dev_buf.at(0));
  CUDA_CHECK(cudaMemcpyAsync(d_x, h_chunk.data(), h_chunk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  layout::Layout lay;
  lay.rows = chunk_rows;
  lay.segments = {
      layout::Segment{.begin = 0, .end = chunk_v, .kind = layout::Kind::video},
      layout::Segment{.begin = chunk_v, .end = chunk_rows, .kind = layout::Kind::audio},
  };
  for (int k = 0; k < chunks; ++k) hess::record_layout(cap, 0, d_x, chunk_rows, 0, lay, stream);
  cap.finalize();

  check::require(cap.reservoir_filled(0, 0) == 128, "stratified video reservoir must hold 128 rows");
  check::require(cap.reservoir_filled(0, 1) == 128, "stratified audio reservoir must hold 128 rows");
  check::require(cap.reservoir_filled(0) == 256, "total stratified reservoir must hold 256 rows");
  check::require(std::filesystem::exists(out_dir / "h3-act-scales.safetensors"),
                 "finalize() must write root blended h3-act-scales.safetensors");
  check::require(std::filesystem::exists(out_dir / "video" / "act_samples.safetensors"),
                 "finalize() must write video/act_samples.safetensors");
  check::require(std::filesystem::exists(out_dir / "audio" / "act_samples.safetensors"),
                 "finalize() must write audio/act_samples.safetensors");
  check::require(std::filesystem::exists(out_dir / "act_samples.safetensors"),
                 "finalize() must write root act_samples.safetensors");

  {
    const Safetensors root_samples(out_dir / "act_samples.safetensors");
    check::require(root_samples.metadata().at("stratified") == "true", "root act_samples must mark stratified=true");
    const TensorView& tv = root_samples.at("blocks.0.attn.qkv_proj");
    check::require(tv.shape.size() == 2 && tv.shape[0] == 256 && tv.shape[1] == dim,
                   "root act_samples shape must be [256, 256]");
  }

  const auto src = model::detail::HessianSource::open(out_dir);
  const auto loaded_samples = src.load_act_samples("blocks.0.attn.qkv_proj", dim);
  check::require(loaded_samples.m_vid == 128 && loaded_samples.m_aud == 128,
                 "HessianSource::load_act_samples must return 128v+128a");
  for (int r = 0; r < loaded_samples.m_vid; ++r) {
    check::require(__bfloat162float(loaded_samples.rows[std::size_t(r) * dim]) > 1.5f,
                   "video reservoir contaminated by audio token");
  }
  for (int r = 0; r < loaded_samples.m_aud; ++r) {
    check::require(__bfloat162float(loaded_samples.rows[std::size_t(loaded_samples.m_vid + r) * dim]) < -9.0f,
                   "audio reservoir contaminated by video token");
  }

  const auto av_scales = src.load_av_act_scales("blocks.0.attn.qkv_proj", dim, 0.35f, 6.0f);
  const Safetensors root_scales(out_dir / "h3-act-scales.safetensors");
  const auto root_vec = read_as<__nv_bfloat16>(root_scales, "blocks.0.attn.qkv_proj");
  check::require(av_scales.size() == root_vec.size() && av_scales.size() == std::size_t(dim),
                 "root h3-act-scales size mismatch");
  for (int c = 0; c < dim; ++c) {
    const float a = __bfloat162float(av_scales[c]);
    const float b = __bfloat162float(root_vec[c]);
    check::require(std::fabs(a - b) / std::max(std::fabs(b), 1e-6f) < 0.02f,
                   "HessianSource::load_av_act_scales must match root h3-act-scales.safetensors");
  }

  {
    const std::filesystem::path single_dir = out_dir / "single_mod";
    hess::CaptureConfig scfg = cfg;
    scfg.out_dir = single_dir;
    scfg.group_names = {"video"};
    hess::Capture scap(scfg);
    layout::Layout slay;
    slay.rows = 1024;
    slay.segments = {layout::Segment{.begin = 0, .end = 1024, .kind = layout::Kind::video}};
    hess::record_layout(scap, 0, d_x, 1024, 0, slay, stream);
    scap.finalize();
    check::require(scap.reservoir_filled(0, 0) == 256, "single-modality capture must keep all 256 tokens in video");
    const auto ssrc = model::detail::HessianSource::open(single_dir);
    const auto ss = ssrc.load_act_samples("blocks.0.attn.qkv_proj", dim);
    check::require(ss.m_vid == 256 && ss.m_aud == 0, "single-modality load_act_samples must return 256v+0a");
  }
  std::printf("[stratified-reservoir] 65536v+512a -> 128v+128a + root scales + single-mod 256v ok\n");
}

void test_av_scales_centered_smooth_and_post_svd_s2(cudaStream_t stream) {
  constexpr int n = 256, k = 256;
  Engine eng(n, k, 32);

  {
    std::vector<double> dv(k, 1.0), da(k, 1.0);
    da[0] = 2500.0;
    da[1] = 16.0;
    const auto rms_s = hess::build_av_act_scales(dv, da, 0.25f, 6.0f, hess::AvScaleMode::rms_blend);
    const float exp0_rms = std::sqrt(0.75f * 1.0f + 0.25f * 36.0f);
    const float exp1_rms = std::sqrt(0.75f * 1.0f + 0.25f * 16.0f);
    check::require(std::fabs(__bfloat162float(rms_s[0]) - exp0_rms) / exp0_rms < 0.01f,
                   "rms_blend must protect 50x audio channel up to ratio_cap=6");
    check::require(std::fabs(__bfloat162float(rms_s[1]) - exp1_rms) / exp1_rms < 0.01f,
                   "rms_blend 4x audio channel mismatch");

    const auto max_s = hess::build_av_act_scales(dv, da, 0.25f, 6.0f, hess::AvScaleMode::capped_max);
    check::require(std::fabs(__bfloat162float(max_s[0]) - 6.0f) < 0.05f, "capped_max 50x channel must cap at 6.0");
    check::require(std::fabs(__bfloat162float(max_s[1]) - 4.0f) < 0.05f, "capped_max 4x channel must stay 4.0");
    const auto zero_s = hess::build_av_act_scales(dv, da, 0.0f, 6.0f, hess::AvScaleMode::capped_max);
    check::require(std::fabs(__bfloat162float(zero_s[0]) - 1.0f) < 0.02f, "capped_max lambda=0 must return pure video");
  }

  Arena buf;
  const std::size_t w_bytes = round_up(std::size_t(n) * k * sizeof(float), std::size_t(256));
  const std::size_t h_bytes = round_up(std::size_t(k) * k * sizeof(double), std::size_t(256));
  const std::size_t x_bytes = round_up(std::size_t(k) * sizeof(__nv_bfloat16), std::size_t(256));
  const std::size_t xcal_bytes = round_up(std::size_t(128) * k * sizeof(__nv_bfloat16), std::size_t(256));
  buf.resize(w_bytes + h_bytes + x_bytes + xcal_bytes);
  auto* d_w = reinterpret_cast<float*>(buf.at(0));
  auto* d_h = reinterpret_cast<double*>(buf.at(w_bytes));
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(buf.at(w_bytes + h_bytes));
  auto* d_xcal = reinterpret_cast<__nv_bfloat16*>(buf.at(w_bytes + h_bytes + x_bytes));

  std::mt19937 rng(2026);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> w(std::size_t(n) * k, 0.0f);
  std::vector<float> u8(std::size_t(n) * 8), v8(std::size_t(8) * k);
  for (auto& v : u8) v = dist(rng) * 2.5f;
  for (auto& v : v8) v = dist(rng) * 2.5f;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < k; ++c) {
      float acc = dist(rng) * 0.10f;
      for (int q = 0; q < 8; ++q) acc += u8[std::size_t(r) * 8 + q] * v8[std::size_t(q) * k + c];
      w[std::size_t(r) * k + c] = acc;
    }
  }

  std::vector<double> col_v(k, 1.0), col_a(k, 1.0);
  for (int c = 0; c < 8; ++c) col_v[c] = 1000.0;
  for (int c = 8; c < 16; ++c) col_a[c] = 50.0;
  std::vector<double> diag_v(k), diag_a(k);
  for (int c = 0; c < k; ++c) {
    diag_v[c] = col_v[c] * col_v[c];
    diag_a[c] = col_a[c] * col_a[c];
  }
  const auto av_xrms = hess::build_av_act_scales(diag_v, diag_a, 0.35f / 1.35f, 6.0f);

  std::vector<double> h(std::size_t(k) * k, 0.0);
  for (int c = 0; c < k; ++c) {
    const double s = double(__bfloat162float(av_xrms[c]));
    h[std::size_t(c) * k + c] = s * s;
  }

  std::vector<__nv_bfloat16> xcal(std::size_t(128) * k);
  for (int r = 0; r < 64; ++r)
    for (int c = 0; c < k; ++c) xcal[std::size_t(r) * k + c] = __float2bfloat16_rn(dist(rng) * float(col_v[c]));
  for (int r = 0; r < 64; ++r)
    for (int c = 0; c < k; ++c) xcal[std::size_t(64 + r) * k + c] = __float2bfloat16_rn(dist(rng) * float(col_a[c]));

  CUDA_CHECK(cudaMemcpyAsync(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_x, av_xrms.data(), av_xrms.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_xcal, xcal.data(), xcal.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  {
    const std::array<float, 5> alphas = {0.0f, 0.10f, 0.20f, 0.30f, 0.40f};
    const auto a_av = eng.search_smooth_alpha(d_w, d_x, d_xcal, 64, 64, 0.35f, n, k, ActQuant::nvfp4, alphas, 0.25f,
                                              4.0f, stream, false);
    const auto a_v = eng.search_smooth_alpha(d_w, d_x, d_xcal, 64, 0, 0.0f, n, k, ActQuant::nvfp4, alphas, 0.25f, 4.0f,
                                             stream, false);
    check::require(std::isfinite(a_av.best_rel_mse) && a_av.best_rel_mse > 0.0, "AV alpha search produced non-finite mse");
    check::require(std::isfinite(a_v.best_rel_mse) && a_v.best_rel_mse > 0.0, "V-only alpha search produced non-finite mse");
    for (double m : a_av.rel_mses)
      check::require(a_av.best_rel_mse <= m + 1e-12, "AV alpha search did not pick minimum mse");
    check::require(std::fabs(a_av.rel_mses[0] - a_v.rel_mses[0]) > 1e-6,
                   "modality-split alpha search must include audio loss when m_aud > 0");
    std::printf("[alpha-av] best_alpha=%.2f av_mse=%.5f vs v_only_mse=%.5f\n", a_av.best_alpha, a_av.best_rel_mse,
                a_v.best_rel_mse);
  }

  {
    Nvfp4Config ncfg;
    ncfg.rank = 16;
    ncfg.outer_iters = 2;
    ncfg.smooth_alpha = 0.5f;
    ncfg.smooth_min = 0.25f;
    ncfg.smooth_max = 4.0f;
    ncfg.use_smooth = true;
    const auto nout = eng.calibrate_nvfp4_layer(d_w, d_x, d_h, n, k, ncfg, stream);

    double log_sum = 0.0;
    for (int c = 0; c < k; ++c) {
      const float s = __bfloat162float(nout.smooth_scale[c]);
      check::require(s >= 0.249f && s <= 4.001f, "NVFP4 smooth_scale violated [0.25, 4.0] clamp: " + std::to_string(s));
      log_sum += std::log(double(s));
    }
    const double gmean = std::exp(log_sum / double(k));
    check::require(gmean >= 0.5 && gmean <= 2.0, "NVFP4 smooth_scale geometric mean not centered: " + std::to_string(gmean));

    Int4Config icfg;
    icfg.rank = 16;
    icfg.outer_iters = 1;
    icfg.smooth_alpha = 0.5f;
    icfg.smooth_min = 0.125f;
    icfg.smooth_max = 16.0f;
    const auto iout = eng.calibrate_int4_layer(d_w, d_x, d_h, n, k, icfg, stream);
    for (int c = 0; c < k; ++c) {
      const float s = __bfloat162float(iout.smooth_scale[c]);
      check::require(s >= 0.124f && s <= 16.001f, "INT4 smooth_scale violated [0.125, 16.0] clamp: " + std::to_string(s));
    }
  }

  {
    std::vector<double> h_id(std::size_t(k) * k, 0.0);
    for (int c = 0; c < k; ++c) h_id[std::size_t(c) * k + c] = 1.0;
    std::vector<__nv_bfloat16> x_ones(k, __float2bfloat16_rn(1.0f));
    CUDA_CHECK(cudaMemcpyAsync(d_h, h_id.data(), h_id.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, x_ones.data(), x_ones.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);

    Nvfp4Config pcfg;
    pcfg.rank = 16;
    pcfg.outer_iters = 2;
    pcfg.use_smooth = false;
    pcfg.compute_baseline = true;
    const auto pout = eng.calibrate_nvfp4_layer(d_w, d_x, d_h, n, k, pcfg, stream);

    float w_amax = 0.0f;
    for (float v : w) w_amax = std::max(w_amax, std::fabs(v));
    const float pre_svd_s2 = linear::nvfp4::global_scale_from_amax(w_amax);
    std::printf("[post-svd-s2] w_amax=%.2f pre_svd_s2=%.5e post_svd_s2=%.5e err=%.5f rtn=%.5f\n", w_amax, pre_svd_s2,
                pout.global_scale, pout.final_rel_err, pout.baseline_rtn_rel_err);
    check::require(pout.global_scale < pre_svd_s2 * 0.25f,
                   "post-SVD global_scale must shrink far below pre-SVD s2 on rank-8 outlier matrix");
    check::require(pout.final_rel_err < pout.baseline_rtn_rel_err && pout.final_rel_err < 0.05,
                   "post-SVD 22-cand Schur-Replay NVFP4 must achieve <5% err and beat RTN");
  }
}

void test_coalesced_multi_chunk_gram_and_parallel_flush(cudaStream_t stream) {
  const std::filesystem::path out_dir = check::scratch("hessian-coalesced-gram-test");
  std::error_code ec;
  std::filesystem::remove_all(out_dir, ec);

  constexpr int dim1 = 1024;
  constexpr int dim2 = 2048;
  constexpr int a_rows = 32;
  constexpr int v_chunk = 64;
  constexpr int v_chunks = 4;
  constexpr int v_rows = v_chunk * v_chunks;
  constexpr int total_rows = a_rows + v_rows;
  const std::size_t tri1 = hess::upper_tri_elems(dim1);
  const std::size_t tri2 = hess::upper_tri_elems(dim2);

  auto make_step_data = [&](std::uint32_t seed, int dim) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(total_rows) * dim);
    for (int r = 0; r < total_rows; ++r) {
      const float s = (r < a_rows) ? 2.5f : 0.9f;
      for (int c = 0; c < dim; ++c) x[std::size_t(r) * dim + c] = __float2bfloat16_rn(dist(rng) * s);
    }
    return x;
  };

  auto accum_ref_tri = [&](const std::vector<__nv_bfloat16>& x, int dim, int r0, int r1, std::vector<double>& tri) {
    std::vector<double> row(static_cast<std::size_t>(dim));
    for (int r = r0; r < r1; ++r) {
      for (int c = 0; c < dim; ++c) row[c] = double(__bfloat162float(x[std::size_t(r) * dim + c]));
      std::size_t off = 0;
      for (int i = 0; i < dim; ++i) {
        const double ri = row[i];
        for (int j = i; j < dim; ++j) tri[off++] += ri * row[j];
      }
    }
  };

  auto check_tri_parity = [&](const std::vector<float>& got, const std::vector<double>& ref_sum, std::uint64_t toks,
                              const char* tag) {
    double diff_sq = 0.0, ref_sq = 0.0;
    const double inv = 1.0 / double(toks);
    for (std::size_t i = 0; i < ref_sum.size(); ++i) {
      const double rv = ref_sum[i] * inv;
      const double d = double(got[i]) - rv;
      diff_sq += d * d;
      ref_sq += rv * rv;
    }
    const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    check::require(rel < 1e-6, std::string(tag) + " coalesced Gram rel_l2=" + std::to_string(rel));
    return rel;
  };

  const auto f1_s1 = make_step_data(101, dim1);
  const auto f2_s1 = make_step_data(102, dim2);
  const auto f1_s2 = make_step_data(201, dim1);
  const auto f2_s2 = make_step_data(202, dim2);
  const auto f1_s3 = make_step_data(301, dim1);
  const auto f2_s3 = make_step_data(302, dim2);

  std::vector<double> ref1_v(tri1, 0.0), ref1_a(tri1, 0.0);
  std::vector<double> ref2_v(tri2, 0.0), ref2_a(tri2, 0.0);
  accum_ref_tri(f1_s1, dim1, 0, a_rows, ref1_a);
  accum_ref_tri(f1_s1, dim1, a_rows, total_rows, ref1_v);
  accum_ref_tri(f2_s1, dim2, 0, a_rows, ref2_a);
  accum_ref_tri(f2_s1, dim2, a_rows, total_rows, ref2_v);
  accum_ref_tri(f1_s2, dim1, 0, a_rows, ref1_a);
  accum_ref_tri(f1_s2, dim1, a_rows, total_rows, ref1_v);
  accum_ref_tri(f2_s2, dim2, 0, a_rows, ref2_a);
  accum_ref_tri(f2_s2, dim2, a_rows, total_rows, ref2_v);

  Arena dev_buf;
  const std::size_t b1 = round_up(std::size_t(total_rows) * dim1 * sizeof(__nv_bfloat16), std::size_t(256));
  const std::size_t b2 = round_up(std::size_t(total_rows) * dim2 * sizeof(__nv_bfloat16), std::size_t(256));
  dev_buf.resize(b1 + b2);
  auto* d_x1 = reinterpret_cast<__nv_bfloat16*>(dev_buf.at(0));
  auto* d_x2 = reinterpret_cast<__nv_bfloat16*>(dev_buf.at(b1));

  layout::Layout lay;
  lay.rows = total_rows;
  lay.segments = {
      layout::Segment{.begin = 0, .end = a_rows, .kind = layout::Kind::audio},
      layout::Segment{.begin = a_rows, .end = total_rows, .kind = layout::Kind::video},
  };

  hess::CaptureConfig cfg;
  cfg.out_dir = out_dir;
  cfg.layers = {
      hess::LayerSpec{.name = "blocks.0.mlp.fc1", .block = 0, .dim = dim1},
      hess::LayerSpec{.name = "blocks.0.mlp.fc2", .block = 0, .dim = dim2},
      hess::LayerSpec{.name = "blocks.1.mlp.fc1", .block = 1, .dim = dim1},
  };
  cfg.reservoir_tokens = 64;
  cfg.group_names = hess::av_group_names();
  cfg.max_dim = dim2;

  auto feed_interleaved_fc1_fc2 = [&](hess::Capture& cap, const std::vector<__nv_bfloat16>& x1,
                                      const std::vector<__nv_bfloat16>& x2) {
    CUDA_CHECK(cudaMemcpyAsync(d_x1, x1.data(), x1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x2, x2.data(), x2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    hess::record_layout(cap, 0, d_x1, a_rows + v_chunk, 0, lay, stream);
    hess::record_layout(cap, 1, d_x2, a_rows + v_chunk, 0, lay, stream);
    for (int ck = 1; ck < v_chunks; ++ck) {
      const int row_off = a_rows + ck * v_chunk;
      hess::record_layout(cap, 0, d_x1 + std::size_t(row_off) * dim1, v_chunk, row_off, lay, stream);
      hess::record_layout(cap, 1, d_x2 + std::size_t(row_off) * dim2, v_chunk, row_off, lay, stream);
    }
  };

  {
    hess::Capture cap(cfg);
    feed_interleaved_fc1_fc2(cap, f1_s1, f2_s1);
    check::require(cap.flush_count() == 2,
                   "4 interleaved fc1/fc2 chunks must only flush audio once per layer (2 total), got " +
                       std::to_string(cap.flush_count()));
    hess::record_layout(cap, 2, d_x1 + std::size_t(a_rows) * dim1, 32, a_rows, lay, stream);
    check::require(cap.flush_count() == 3,
                   "switching slot0 to blocks.1.fc1 must flush blocks.0.fc1 without evicting blocks.0.fc2, got " +
                       std::to_string(cap.flush_count()));

    feed_interleaved_fc1_fc2(cap, f1_s2, f2_s2);
    cap.finalize(stream);
    check::require(cap.flush_count() == 9,
                   "2 interleaved steps + 1 small layer must execute 9 flushes total (0 fc1/fc2 ping-pong), got " +
                       std::to_string(cap.flush_count()));
  }

  const auto v_man1 = hess::read_manifest(out_dir / "video");
  const auto a_man1 = hess::read_manifest(out_dir / "audio");
  const double r1_v = check_tri_parity(hess::load_upper_tri(out_dir / "video", v_man1[0]), ref1_v, 2 * v_rows, "fc1_v");
  const double r2_v = check_tri_parity(hess::load_upper_tri(out_dir / "video", v_man1[1]), ref2_v, 2 * v_rows, "fc2_v");
  const double r1_a = check_tri_parity(hess::load_upper_tri(out_dir / "audio", a_man1[0]), ref1_a, 2 * a_rows, "fc1_a");
  const double r2_a = check_tri_parity(hess::load_upper_tri(out_dir / "audio", a_man1[1]), ref2_a, 2 * a_rows, "fc2_a");

  accum_ref_tri(f1_s3, dim1, 0, a_rows, ref1_a);
  accum_ref_tri(f1_s3, dim1, a_rows, total_rows, ref1_v);
  accum_ref_tri(f2_s3, dim2, 0, a_rows, ref2_a);
  accum_ref_tri(f2_s3, dim2, a_rows, total_rows, ref2_v);
  {
    hess::Capture cap2(cfg);
    feed_interleaved_fc1_fc2(cap2, f1_s3, f2_s3);
    cap2.finalize(stream);
    check::require(cap2.flush_count() == 4,
                   "resumed 4-chunk interleaved fc1/fc2 capture must execute exactly 4 flushes, got " +
                       std::to_string(cap2.flush_count()));
  }

  const auto v_man2 = hess::read_manifest(out_dir / "video");
  const auto a_man2 = hess::read_manifest(out_dir / "audio");
  const double r2_vr = check_tri_parity(hess::load_upper_tri(out_dir / "video", v_man2[1]), ref2_v, 3 * v_rows, "fc2_vr");
  const double r2_ar = check_tri_parity(hess::load_upper_tri(out_dir / "audio", a_man2[1]), ref2_a, 3 * a_rows, "fc2_ar");
  std::printf("[coalesced-2slot] fc1(%d)/fc2(%d) interleaved 4-chunk flushes=4/step rel_l2: fc1(%.2e,%.2e) fc2(%.2e,%.2e) resume(%.2e,%.2e) ok\n",
              dim1, dim2, r1_v, r1_a, r2_v, r2_a, r2_vr, r2_ar);
}

void test_bimodal_av_outlier_oracle(cudaStream_t stream) {
  const std::filesystem::path out_dir = check::scratch("hessian-bimodal-av-oracle");
  std::error_code ec;
  std::filesystem::remove_all(out_dir, ec);

  constexpr int n = 256, k = 256;
  constexpr int rows_v = 1970;  // 98.5%
  constexpr int rows_a = 30;    // 1.5%
  constexpr int total_rows = rows_v + rows_a;

  hess::CaptureConfig ccfg;
  ccfg.out_dir = out_dir;
  ccfg.layers = {hess::LayerSpec{.name = "blocks.0.attn.qkv_proj", .block = 0, .dim = k}};
  ccfg.reservoir_tokens = 64;
  ccfg.save_safetensors = true;
  ccfg.clips = 1;
  ccfg.group_names = hess::av_group_names();
  ccfg.max_dim = model::ffn;
  hess::Capture cap(ccfg);

  std::mt19937 rng(202604);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_x(std::size_t(total_rows) * k);
  std::vector<double> ref_v_sq(k, 0.0), ref_a_sq(k, 0.0);
  for (int r = 0; r < total_rows; ++r) {
    const bool is_audio = (r >= rows_v);
    for (int c = 0; c < k; ++c) {
      const float gain = (is_audio && c < 4) ? 50.0f : 1.0f;
      const __nv_bfloat16 b = __float2bfloat16_rn(dist(rng) * gain);
      h_x[std::size_t(r) * k + c] = b;
      const double v = static_cast<double>(__bfloat162float(b));
      if (is_audio) ref_a_sq[c] += v * v;
      else ref_v_sq[c] += v * v;
    }
  }

  Arena io;
  const std::size_t x_b = round_up(h_x.size() * sizeof(__nv_bfloat16), std::size_t(256));
  const std::size_t w_b = round_up(std::size_t(n) * k * sizeof(float), std::size_t(256));
  const std::size_t h_b = round_up(std::size_t(k) * k * sizeof(double), std::size_t(256));
  const std::size_t s_b = round_up(std::size_t(k) * sizeof(__nv_bfloat16), std::size_t(256));
  io.resize(x_b + w_b + h_b + s_b);
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(io.at(0));
  auto* d_w = reinterpret_cast<float*>(io.at(x_b));
  auto* d_h = reinterpret_cast<double*>(io.at(x_b + w_b));
  auto* d_xrms = reinterpret_cast<__nv_bfloat16*>(io.at(x_b + w_b + h_b));
  CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  layout::Layout lay;
  lay.rows = total_rows;
  lay.segments = {
      layout::Segment{.begin = 0, .end = rows_v, .kind = layout::Kind::video},
      layout::Segment{.begin = rows_v, .end = total_rows, .kind = layout::Kind::audio},
  };
  hess::record_layout(cap, 0, d_x, total_rows, 0, lay, stream);
  cap.finalize(stream);

  const auto sv = cap.stats(0, int(hess::Modality::video));
  const auto sa = cap.stats(0, int(hess::Modality::audio));
  check::require(sv.tokens == std::uint64_t(rows_v) && sa.tokens == std::uint64_t(rows_a),
                 "bimodal AV 98.5%/1.5% token counts mismatch");
  check::require(sv.diag_rms_rel_err < 1e-3 && sa.diag_rms_rel_err < 1e-3,
                 "bimodal AV 50x channel Hessian diag error too high");

  const auto v_man = hess::read_manifest(out_dir / "video");
  const auto a_man = hess::read_manifest(out_dir / "audio");
  std::vector<double> hv_full, ha_full;
  unpack_upper_to_full_f64_host(hess::load_upper_tri(out_dir / "video", v_man[0]), k, hv_full);
  unpack_upper_to_full_f64_host(hess::load_upper_tri(out_dir / "audio", a_man[0]), k, ha_full);

  std::vector<double> diag_v(k), diag_a(k), h_mix(std::size_t(k) * k);
  for (int c = 0; c < k; ++c) {
    diag_v[c] = std::max(hv_full[std::size_t(c) * k + c], 1e-8);
    diag_a[c] = std::max(ha_full[std::size_t(c) * k + c], 1e-8);
  }
  // Audio outlier channels 0..3 must reflect the ~50x spike vs video.
  check::require(std::sqrt(diag_a[0] / diag_v[0]) > 25.0, "50x audio channel outlier not captured in H_a");
  const auto av_sc = hess::build_av_act_scales(diag_v, diag_a, 0.15f, 4.0f);
  const float rv0 = static_cast<float>(std::sqrt(diag_v[0]));
  const float rav0 = __bfloat162float(av_sc[0]);
  const float expected0 = std::sqrt(0.85f * rv0 * rv0 + 0.15f * (4.0f * rv0) * (4.0f * rv0));
  check::require(std::fabs(rav0 - expected0) / expected0 < 0.02f, "bimodal AV scale must cap 50x spike at ratio_cap=4");

  for (std::size_t i = 0; i < h_mix.size(); ++i) h_mix[i] = 0.85 * hv_full[i] + 0.15 * ha_full[i];

  std::vector<float> w(std::size_t(n) * k);
  for (float& v : w) v = dist(rng) * 0.08f;
  // 150x weight spikes aligned with the bimodal channels.
  w[0 * k + 0] = 12.0f;
  w[1 * k + 1] = -12.0f;
  w[2 * k + 2] = 12.0f;
  w[3 * k + 3] = -12.0f;

  CUDA_CHECK(cudaMemcpyAsync(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h, h_mix.data(), h_mix.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_xrms, av_sc.data(), av_sc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  Engine eng(n, k, 32);
  Int4Config icfg;
  icfg.rank = 16;
  icfg.outer_iters = 2;
  const auto iout = eng.calibrate_int4_layer(d_w, d_xrms, d_h, n, k, icfg, stream);
  check::require(std::isfinite(iout.final_rel_err) && iout.final_rel_err < iout.baseline_rtn_rel_err,
                 "bimodal AV 150x-spike INT4 GPTQ must be finite and beat RTN");

  Nvfp4Config ncfg;
  ncfg.rank = 16;
  ncfg.outer_iters = 2;
  ncfg.use_smooth = true;
  ncfg.smooth_alpha = 0.5f;
  const auto nout = eng.calibrate_nvfp4_layer(d_w, d_xrms, d_h, n, k, ncfg, stream);
  check::require(std::isfinite(nout.final_rel_err) && std::isfinite(nout.global_scale) &&
                     nout.final_rel_err < nout.baseline_rtn_rel_err,
                 "bimodal AV 150x-spike NVFP4 GPTQ must be finite and beat RTN");

  const std::array<float, 4> alphas = {0.25f, 0.50f, 0.75f, 0.85f};
  constexpr int m_vid_cal = 98;
  const auto ares = eng.search_smooth_alpha(d_w, d_xrms, d_x + std::size_t(rows_v - m_vid_cal) * k, m_vid_cal, rows_a,
                                            0.25f, n, k, ActQuant::int4_h256, alphas, 0.125f, 16.0f, stream);
  check::require(std::isfinite(ares.best_alpha) && std::isfinite(ares.best_rel_mse) && ares.best_rel_mse >= 0.0,
                 "bimodal AV search_smooth_alpha must return finite result");

  std::filesystem::remove_all(out_dir, ec);
  std::printf("PASS bimodal_av_outlier_oracle: int4=%.4f<%.4f nvfp4=%.4f<%.4f best_alpha=%.2f\n",
              iout.final_rel_err, iout.baseline_rtn_rel_err, nout.final_rel_err, nout.baseline_rtn_rel_err,
              ares.best_alpha);
}

void test_hessian_fp64_fallback_real_spd_oracle(cudaStream_t stream) {
  constexpr int n = 16;
  constexpr int k_ill = 256;
  constexpr int k_ovf = 512;
  Engine eng(n, k_ovf, 8);

  Arena buf;
  const std::size_t w_bytes = round_up(std::size_t(n) * k_ovf * sizeof(float), std::size_t(256));
  const std::size_t h_bytes = round_up(std::size_t(k_ovf) * k_ovf * sizeof(double), std::size_t(256));
  const std::size_t x_bytes = round_up(std::size_t(k_ovf) * sizeof(__nv_bfloat16), std::size_t(256));
  buf.resize(w_bytes + h_bytes + x_bytes);
  auto* d_w = reinterpret_cast<float*>(buf.at(0));
  auto* d_h = reinterpret_cast<double*>(buf.at(w_bytes));
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(buf.at(w_bytes + h_bytes));

  std::mt19937 rng(10101);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> w_ill(std::size_t(n) * k_ill);
  for (float& v : w_ill) v = dist(rng) * 0.05f;
  std::vector<__nv_bfloat16> x_ill(static_cast<std::size_t>(k_ill), __float2bfloat16_rn(1.0f));

  std::array<std::vector<double>, 4> basis;
  for (int m = 0; m < 4; ++m) {
    basis[std::size_t(m)].resize(static_cast<std::size_t>(k_ill));
    double norm_sq = 0.0;
    for (int i = 0; i < k_ill; ++i) {
      const double v = std::sin(double(m + 1) * 0.731 * double(i) + 0.19 * double(m) + 0.37);
      basis[std::size_t(m)][std::size_t(i)] = v;
      norm_sq += v * v;
    }
    const double inv_norm = 1.0 / std::sqrt(norm_sq);
    for (double& v : basis[std::size_t(m)]) v *= inv_norm;
  }
  std::vector<double> h_ill(std::size_t(k_ill) * k_ill, 0.0);
  for (int i = 0; i < k_ill; ++i) {
    for (int j = 0; j < k_ill; ++j) {
      double val = (i == j) ? 1e-3 : 0.0;
      for (int m = 0; m < 4; ++m) val += 1e6 * basis[std::size_t(m)][std::size_t(i)] * basis[std::size_t(m)][std::size_t(j)];
      h_ill[std::size_t(i) * k_ill + j] = val;
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(d_w, w_ill.data(), w_ill.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h, h_ill.data(), h_ill.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_x, x_ill.data(), x_ill.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  const std::size_t notes_before = perf::state().snapshot().note_count("hessian_gptq_fp64_fallback");

  Int4Config icfg_ill;
  icfg_ill.rank = 0;
  icfg_ill.group_size = 256;
  icfg_ill.outer_iters = 1;
  icfg_ill.damping = 1e-7;
  icfg_ill.smooth_alpha = 0.5f;
  icfg_ill.group_actorder = true;
  icfg_ill.compute_baseline = true;
  icfg_ill.clip_ratios = {1.0f};
  const auto iout_ill = eng.calibrate_int4_layer(d_w, d_x, d_h, n, k_ill, icfg_ill, stream);
  check::require(iout_ill.used_fp64_fallback, "ill-conditioned INT4 SPD matrix must trigger automatic fp64 fallback");
  check::require(std::isfinite(iout_ill.final_rel_err) && iout_ill.final_rel_err > 0.0 &&
                     iout_ill.final_rel_err < iout_ill.baseline_rtn_rel_err,
                 "fp64 fallback INT4 GPTQ must beat RTN: rel=" + std::to_string(iout_ill.final_rel_err) +
                     " rtn=" + std::to_string(iout_ill.baseline_rtn_rel_err));
  check::require(iout_ill.q_weight.size() == std::size_t(n) * (k_ill / 2), "fp64 fallback INT4 q_weight size mismatch");
  check::require(perf::state().snapshot().note_count("hessian_gptq_fp64_fallback") == notes_before + 1,
                 "fp64 fallback must record perf telemetry note for INT4");

  Nvfp4Config ncfg_ill;
  ncfg_ill.rank = 0;
  ncfg_ill.outer_iters = 1;
  ncfg_ill.damping = 1e-7;
  ncfg_ill.use_smooth = true;
  ncfg_ill.smooth_alpha = 0.5f;
  ncfg_ill.hadamard16 = true;
  ncfg_ill.group_actorder = true;
  ncfg_ill.compute_baseline = true;
  const auto nout_ill = eng.calibrate_nvfp4_layer(d_w, d_x, d_h, n, k_ill, ncfg_ill, stream);
  check::require(nout_ill.used_fp64_fallback, "ill-conditioned NVFP4 SPD matrix must trigger automatic fp64 fallback");
  check::require(std::isfinite(nout_ill.final_rel_err) && nout_ill.final_rel_err > 0.0 &&
                     nout_ill.final_rel_err < nout_ill.baseline_rtn_rel_err,
                 "fp64 fallback NVFP4 GPTQ must beat RTN: rel=" + std::to_string(nout_ill.final_rel_err) +
                     " rtn=" + std::to_string(nout_ill.baseline_rtn_rel_err));
  check::require(perf::state().snapshot().note_count("hessian_gptq_fp64_fallback") == notes_before + 2,
                 "fp64 fallback must record perf telemetry note for NVFP4");

  std::vector<float> w_ovf(std::size_t(n) * k_ovf);
  for (float& v : w_ovf) v = dist(rng) * 0.05f;
  std::vector<__nv_bfloat16> x_ovf(static_cast<std::size_t>(k_ovf), __float2bfloat16_rn(1.0f));
  std::vector<double> h_unit(std::size_t(k_ovf) * k_ovf, 0.0);
  for (int i = 0; i < 256; ++i) {
    h_unit[std::size_t(i) * k_ovf + i] = 1.0;
    h_unit[std::size_t(i + 256) * k_ovf + (i + 256)] = 16.0;
    h_unit[std::size_t(i) * k_ovf + (i + 256)] = 1.5;
    h_unit[std::size_t(i + 256) * k_ovf + i] = 1.5;
    if (i + 1 < 256) {
      h_unit[std::size_t(i) * k_ovf + (i + 1)] = 0.25;
      h_unit[std::size_t(i + 1) * k_ovf + i] = 0.25;
      h_unit[std::size_t(i + 256) * k_ovf + (i + 257)] = 4.0;
      h_unit[std::size_t(i + 257) * k_ovf + (i + 256)] = 4.0;
    }
  }
  std::vector<double> h_hi(h_unit.size());
  for (std::size_t i = 0; i < h_unit.size(); ++i) h_hi[i] = h_unit[i] * 1e39;

  CUDA_CHECK(cudaMemcpyAsync(d_w, w_ovf.data(), w_ovf.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_x, x_ovf.data(), x_ovf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  Int4Config icfg_ovf;
  icfg_ovf.rank = 0;
  icfg_ovf.group_size = 256;
  icfg_ovf.outer_iters = 1;
  icfg_ovf.damping = 0.01;
  icfg_ovf.smooth_alpha = 0.5f;
  icfg_ovf.group_actorder = true;
  icfg_ovf.compute_baseline = true;
  icfg_ovf.clip_ratios = {0.85f, 0.92f, 1.00f};

  CUDA_CHECK(cudaMemcpyAsync(d_h, h_unit.data(), h_unit.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  const auto unit_iout = eng.calibrate_int4_layer(d_w, d_x, d_h, n, k_ovf, icfg_ovf, stream);

  CUDA_CHECK(cudaMemcpyAsync(d_h, h_hi.data(), h_hi.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  const auto hi_iout = eng.calibrate_int4_layer(d_w, d_x, d_h, n, k_ovf, icfg_ovf, stream);

  check::require(!unit_iout.used_fp64_fallback, "well-conditioned unit-scale INT4 layer must stay on fp32 fast path");
  check::require(hi_iout.used_fp64_fallback, "fp32-overflow INT4 layer must trigger automatic fp64 fallback");
  check::require(std::isfinite(hi_iout.final_rel_err) && hi_iout.final_rel_err < hi_iout.baseline_rtn_rel_err,
                 "fp64 overflow rebuild INT4 GPTQ must beat RTN");
  check::require(std::fabs(hi_iout.final_rel_err - unit_iout.final_rel_err) < 1e-3,
                 "fp64 overflow rebuild INT4 must preserve scale invariance: hi=" +
                     std::to_string(hi_iout.final_rel_err) + " unit=" + std::to_string(unit_iout.final_rel_err));
  check::require(std::fabs(hi_iout.baseline_rtn_rel_err - unit_iout.baseline_rtn_rel_err) < 1e-3,
                 "fp64 overflow rebuild INT4 RTN baseline mismatch");
  check::require(std::memcmp(hi_iout.smooth_scale.data(), unit_iout.smooth_scale.data(),
                             hi_iout.smooth_scale.size() * sizeof(__nv_bfloat16)) == 0,
                 "smooth_scale must be bit-identical between fp32 and fp64 fallback paths");
  std::size_t q_mismatch = 0;
  for (std::size_t i = 0; i < hi_iout.q_weight.size(); ++i)
    if (hi_iout.q_weight[i] != unit_iout.q_weight[i]) ++q_mismatch;
  check::require(double(q_mismatch) / double(hi_iout.q_weight.size()) < 0.01,
                 "fp64 group_actorder recomputation must match unit-scale q_weight: mismatch=" +
                     std::to_string(q_mismatch));

  Nvfp4Config ncfg_ovf;
  ncfg_ovf.rank = 0;
  ncfg_ovf.outer_iters = 1;
  ncfg_ovf.damping = 0.01;
  ncfg_ovf.use_smooth = true;
  ncfg_ovf.smooth_alpha = 0.5f;
  ncfg_ovf.hadamard16 = true;
  ncfg_ovf.group_actorder = true;
  ncfg_ovf.compute_baseline = true;

  CUDA_CHECK(cudaMemcpyAsync(d_h, h_unit.data(), h_unit.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  const auto unit_nout = eng.calibrate_nvfp4_layer(d_w, d_x, d_h, n, k_ovf, ncfg_ovf, stream);

  CUDA_CHECK(cudaMemcpyAsync(d_h, h_hi.data(), h_hi.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  const auto hi_nout = eng.calibrate_nvfp4_layer(d_w, d_x, d_h, n, k_ovf, ncfg_ovf, stream);

  check::require(!unit_nout.used_fp64_fallback, "well-conditioned unit-scale NVFP4 layer must stay on fp32 fast path");
  check::require(hi_nout.used_fp64_fallback, "fp32-overflow NVFP4 layer must trigger automatic fp64 fallback");
  check::require(std::isfinite(hi_nout.final_rel_err) && hi_nout.final_rel_err < hi_nout.baseline_rtn_rel_err,
                 "fp64 overflow rebuild NVFP4 GPTQ must beat RTN");
  check::require(std::fabs(hi_nout.final_rel_err - unit_nout.final_rel_err) < 1e-3,
                 "fp64 overflow rebuild NVFP4 must preserve scale invariance: hi=" +
                     std::to_string(hi_nout.final_rel_err) + " unit=" + std::to_string(unit_nout.final_rel_err));
  check::require(std::fabs(hi_nout.baseline_rtn_rel_err - unit_nout.baseline_rtn_rel_err) < 1e-3,
                 "fp64 overflow rebuild NVFP4 RTN baseline mismatch");

  std::printf("PASS hessian_fp64_fallback_real_spd_oracle: ill(int4=%.4f<%.4f nvfp4=%.4f<%.4f) "
              "ovf_scale(int4=%.4f~%.4f q_diff=%zu/%zu nvfp4=%.4f~%.4f)\n",
              iout_ill.final_rel_err, iout_ill.baseline_rtn_rel_err, nout_ill.final_rel_err,
              nout_ill.baseline_rtn_rel_err, hi_iout.final_rel_err, unit_iout.final_rel_err, q_mismatch,
              hi_iout.q_weight.size(), hi_nout.final_rel_err, unit_nout.final_rel_err);
}

}

int main() {
  return test_gpu::run("kernels_hessian_gptq", [] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_capture_and_av_scales(stream);
    test_stratified_reservoir_and_oob_guard(stream);
    test_coalesced_multi_chunk_gram_and_parallel_flush(stream);
    test_av_scales_centered_smooth_and_post_svd_s2(stream);
    test_fp64_gptq_oracle(stream);
    test_synthetic_engine_and_guards(stream);
    test_bimodal_av_outlier_oracle(stream);
    test_hessian_fp64_fallback_real_spd_oracle(stream);

    const std::filesystem::path hess_dir = os::env_var("H3_HESSIANS_DIR");
    const std::filesystem::path ckpt_path = [] {
      if (const std::string env = os::env_var("H3_CHECKPOINT"); !env.empty()) return std::filesystem::path(env);
      try {
        return check::checkpoint();
      } catch (...) {
        return std::filesystem::path{};
      }
    }();
    const std::filesystem::path act_path = [&] {
      if (const std::string env = os::env_var("H3_ACT_SCALES"); !env.empty()) return std::filesystem::path(env);
      try {
        return quant::resolve_act_scales({}, ckpt_path,
                                         {.primary_filename = "h3-act-scales.safetensors", .fallback_filename = {}, .model_label = "H3"});
      } catch (...) {
        return std::filesystem::path{};
      }
    }();
    const std::filesystem::path audio_act_path = os::env_var("H3_AUDIO_ACT_SCALES");

    nlohmann::json report;
    if (!hess_dir.empty() && std::filesystem::exists(hess_dir / "manifest.json") && std::filesystem::exists(ckpt_path) &&
        !act_path.empty()) {
      Engine eng(28672, 14336, 32);
      std::printf("[engine] VRAM=%.2f GiB\n", double(eng.vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
      test_cholesky_retry_and_real_block0(eng, hess_dir, stream, report);
      test_16layer_parity_and_nvfp4_and_av(eng, ckpt_path, act_path, hess_dir, audio_act_path, stream, report);
    }

    if (const std::string json_out = os::env_var("H3_HESSIAN_BENCH_JSON"); !json_out.empty() && !report.empty()) {
      std::ofstream jf(json_out);
      if (jf) jf << report.dump(2) << "\n";
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
