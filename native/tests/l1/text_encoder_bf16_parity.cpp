#include "common/test_support.h"
#include "core/bf16.h"
#include "core/check.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "text/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace te = tela::text_encoder;
namespace fs = std::filesystem;
using check::require;

double next_u01(std::uint64_t& state) {
  state = state * 6364136223846793005ull + 1442695040888963407ull;
  return double((state >> 11) & ((1ull << 53) - 1)) / double(1ull << 53);
}

std::vector<__nv_bfloat16> rand_bf16(std::uint64_t& rng, std::size_t n, double scale, double bias = 0.0) {
  std::vector<__nv_bfloat16> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double v = (next_u01(rng) * 2.0 - 1.0) * scale + bias;
    out[i] = bf16::from_f32<__nv_bfloat16>(float(v));
  }
  return out;
}

double bf(const __nv_bfloat16& v) { return double(bf16::to_f32(v)); }

void rms_norm_cpu(const double* x, const __nv_bfloat16* w, int rows, int hidden, double eps, std::vector<double>& out) {
  out.resize(std::size_t(rows) * hidden);
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int c = 0; c < hidden; ++c) {
      const double v = x[std::size_t(r) * hidden + c];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / double(hidden) + eps);
    for (int c = 0; c < hidden; ++c) out[std::size_t(r) * hidden + c] = x[std::size_t(r) * hidden + c] * inv * bf(w[c]);
  }
}

void matmul_cpu(const double* x, const __nv_bfloat16* w, const __nv_bfloat16* b, int m, int n, int k,
                std::vector<double>& y) {
  y.assign(std::size_t(m) * n, 0.0);
  for (int r = 0; r < m; ++r) {
    for (int o = 0; o < n; ++o) {
      double acc = b ? bf(b[o]) : 0.0;
      const double* xr = x + std::size_t(r) * k;
      const __nv_bfloat16* wo = w + std::size_t(o) * k;
      for (int c = 0; c < k; ++c) acc += xr[c] * bf(wo[c]);
      y[std::size_t(r) * n + o] = acc;
    }
  }
}

void apply_head_norm_rope(double* vec, const __nv_bfloat16* norm_w, double eps, const float2* rope_row, int head_dim) {
  if (norm_w) {
    double ss = 0.0;
    for (int d = 0; d < head_dim; ++d) ss += vec[d] * vec[d];
    const double inv = 1.0 / std::sqrt(ss / double(head_dim) + eps);
    for (int d = 0; d < head_dim; ++d) vec[d] = vec[d] * inv * bf(norm_w[d]);
  }
  const int half = head_dim / 2;
  for (int j = 0; j < half; ++j) {
    const double c = double(rope_row[j].x), s = double(rope_row[j].y);
    const double x0 = vec[j], x1 = vec[j + half];
    vec[j] = x0 * c - x1 * s;
    vec[j + half] = x1 * c + x0 * s;
  }
}

double cosine_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& want) {
  require(got.size() == want.size(), "bf16 parity size mismatch");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = bf(got[i]);
    require(std::isfinite(a), "non-finite output from BF16 encoder");
    const double b = want[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  return dot / std::sqrt(std::max(na * nb, 1e-30));
}

struct SynthSpec {
  const char* name;
  std::string lm_prefix;
  int layers;
  int vocab;
  int hidden;
  int q_heads;
  int kv_heads;
  int ffn;
  bool has_qk_norm;
  bool has_qkv_bias;
  bool has_final_norm;
  float rope_theta;
  std::array<int, 3> mrope_section;
  bool mrope_interleaved;
  bool write_config_json;
};

void run_synth_bf16_parity(const SynthSpec& sp, const fs::path& tok_dir, cudaStream_t stream) {
  const check::ScratchDir tmp(std::string("te_bf16_parity_") + sp.name);
  const fs::path ckpt_path = tmp.dir / "model.safetensors";

  std::uint64_t rng = sp.has_qkv_bias ? 0x2507BF16ULL : 0x3004BF16ULL;
  const int hd = 128;
  const int q_dim = sp.q_heads * hd;
  const int kv_dim = sp.kv_heads * hd;
  const double s_w = 0.02;

  struct LayerWeights {
    std::vector<__nv_bfloat16> ln1, ln2, q_norm, k_norm;
    std::vector<__nv_bfloat16> wq, wk, wv, wo, wg, wu, wd;
    std::vector<__nv_bfloat16> bq, bk, bv;
  };
  const std::vector<__nv_bfloat16> embed = rand_bf16(rng, std::size_t(sp.vocab) * sp.hidden, 0.5);
  const std::vector<__nv_bfloat16> final_norm = rand_bf16(rng, std::size_t(sp.hidden), 0.2, 1.0);
  std::vector<LayerWeights> lw(static_cast<std::size_t>(sp.layers));
  std::vector<std::pair<std::string, TensorView>> tensors;

  auto push = [&](const std::string& key, const std::vector<__nv_bfloat16>& buf, std::vector<std::int64_t> shape) {
    tensors.push_back({key, {Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(buf.data()),
                             buf.size() * sizeof(__nv_bfloat16)}});
  };
  push(sp.lm_prefix + "embed_tokens.weight", embed, {sp.vocab, sp.hidden});
  if (sp.has_final_norm) push(sp.lm_prefix + "norm.weight", final_norm, {sp.hidden});

  for (int l = 0; l < sp.layers; ++l) {
    auto& w = lw[std::size_t(l)];
    const std::string p = sp.lm_prefix + "layers." + std::to_string(l) + ".";
    w.ln1 = rand_bf16(rng, std::size_t(sp.hidden), 0.15, 1.0);
    w.ln2 = rand_bf16(rng, std::size_t(sp.hidden), 0.15, 1.0);
    w.wq = rand_bf16(rng, std::size_t(q_dim) * sp.hidden, s_w);
    w.wk = rand_bf16(rng, std::size_t(kv_dim) * sp.hidden, s_w);
    w.wv = rand_bf16(rng, std::size_t(kv_dim) * sp.hidden, s_w);
    w.wo = rand_bf16(rng, std::size_t(sp.hidden) * q_dim, s_w);
    w.wg = rand_bf16(rng, std::size_t(sp.ffn) * sp.hidden, s_w);
    w.wu = rand_bf16(rng, std::size_t(sp.ffn) * sp.hidden, s_w);
    w.wd = rand_bf16(rng, std::size_t(sp.hidden) * sp.ffn, s_w);
    push(p + "input_layernorm.weight", w.ln1, {sp.hidden});
    push(p + "post_attention_layernorm.weight", w.ln2, {sp.hidden});
    push(p + "self_attn.q_proj.weight", w.wq, {q_dim, sp.hidden});
    push(p + "self_attn.k_proj.weight", w.wk, {kv_dim, sp.hidden});
    push(p + "self_attn.v_proj.weight", w.wv, {kv_dim, sp.hidden});
    push(p + "self_attn.o_proj.weight", w.wo, {sp.hidden, q_dim});
    push(p + "mlp.gate_proj.weight", w.wg, {sp.ffn, sp.hidden});
    push(p + "mlp.up_proj.weight", w.wu, {sp.ffn, sp.hidden});
    push(p + "mlp.down_proj.weight", w.wd, {sp.hidden, sp.ffn});
    if (sp.has_qk_norm) {
      w.q_norm = rand_bf16(rng, std::size_t(hd), 0.15, 1.0);
      w.k_norm = rand_bf16(rng, std::size_t(hd), 0.15, 1.0);
      push(p + "self_attn.q_norm.weight", w.q_norm, {hd});
      push(p + "self_attn.k_norm.weight", w.k_norm, {hd});
    }
    if (sp.has_qkv_bias) {
      w.bq = rand_bf16(rng, std::size_t(q_dim), 0.08);
      w.bk = rand_bf16(rng, std::size_t(kv_dim), 0.08);
      w.bv = rand_bf16(rng, std::size_t(kv_dim), 0.08);
      push(p + "self_attn.q_proj.bias", w.bq, {q_dim});
      push(p + "self_attn.k_proj.bias", w.bk, {kv_dim});
      push(p + "self_attn.v_proj.bias", w.bv, {kv_dim});
    }
  }
  write_safetensors(ckpt_path, tensors);

  if (sp.write_config_json) {
    std::ofstream out(tmp.dir / "config.json");
    out << "{\"hidden_size\":" << sp.hidden << ",\"num_attention_heads\":" << sp.q_heads
        << ",\"num_key_value_heads\":" << sp.kv_heads << ",\"rms_norm_eps\":1e-6,\"rope_theta\":" << sp.rope_theta
        << ",\"rope_scaling\":{\"type\":\"mrope\",\"mrope_section\":[" << sp.mrope_section[0] << ","
        << sp.mrope_section[1] << "," << sp.mrope_section[2] << "],\"mrope_interleaved\":"
        << (sp.mrope_interleaved ? "true" : "false") << "}}";
  }

  const std::vector<std::int32_t> ids = {0, 3, 1, 5, 2, 4, 1, 6, 7};
  const int rows = int(ids.size());
  const std::vector<float> pos3d = {
      0, 1, 2, 2, 2, 2, 5, 6, 7,
      0, 1, 2, 2, 3, 3, 5, 6, 7,
      0, 1, 2, 3, 2, 3, 5, 6, 7,
  };

  auto cpu_forward = [&](const te::Config& cfg, std::span<const float> positions, bool apply_final) {
    std::vector<double> h(std::size_t(rows) * sp.hidden);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < sp.hidden; ++c) h[std::size_t(r) * sp.hidden + c] = bf(embed[std::size_t(ids[r]) * sp.hidden + c]);
    }
    const auto rope_tbl = te::rope(positions, rows, cfg);
    const int pairs = hd / 2;
    const int gqa = sp.q_heads / sp.kv_heads;
    const double attn_scale = 1.0 / std::sqrt(double(hd));

    std::vector<double> normed, q, k, v, attn_out, delta, gate, up, act;
    for (int l = 0; l < sp.layers; ++l) {
      const auto& w = lw[std::size_t(l)];
      rms_norm_cpu(h.data(), w.ln1.data(), rows, sp.hidden, cfg.rms_eps, normed);
      matmul_cpu(normed.data(), w.wq.data(), sp.has_qkv_bias ? w.bq.data() : nullptr, rows, q_dim, sp.hidden, q);
      matmul_cpu(normed.data(), w.wk.data(), sp.has_qkv_bias ? w.bk.data() : nullptr, rows, kv_dim, sp.hidden, k);
      matmul_cpu(normed.data(), w.wv.data(), sp.has_qkv_bias ? w.bv.data() : nullptr, rows, kv_dim, sp.hidden, v);

      for (int r = 0; r < rows; ++r) {
        const float2* rp = &rope_tbl[std::size_t(r) * pairs];
        for (int qh = 0; qh < sp.q_heads; ++qh)
          apply_head_norm_rope(&q[std::size_t(r) * q_dim + qh * hd], sp.has_qk_norm ? w.q_norm.data() : nullptr,
                               cfg.rms_eps, rp, hd);
        for (int kh = 0; kh < sp.kv_heads; ++kh)
          apply_head_norm_rope(&k[std::size_t(r) * kv_dim + kh * hd], sp.has_qk_norm ? w.k_norm.data() : nullptr,
                               cfg.rms_eps, rp, hd);
      }

      attn_out.assign(std::size_t(rows) * q_dim, 0.0);
      for (int r = 0; r < rows; ++r) {
        for (int qh = 0; qh < sp.q_heads; ++qh) {
          const int kh = qh / gqa;
          std::vector<double> logits(std::size_t(r) + 1);
          double mx = -1e30;
          for (int kk = 0; kk <= r; ++kk) {
            double s = 0.0;
            for (int d = 0; d < hd; ++d)
              s += q[std::size_t(r) * q_dim + qh * hd + d] * k[std::size_t(kk) * kv_dim + kh * hd + d];
            logits[std::size_t(kk)] = s * attn_scale;
            mx = std::max(mx, logits[std::size_t(kk)]);
          }
          double denom = 0.0;
          for (double& lv : logits) {
            lv = std::exp(lv - mx);
            denom += lv;
          }
          for (int kk = 0; kk <= r; ++kk) {
            const double p = logits[std::size_t(kk)] / denom;
            for (int d = 0; d < hd; ++d)
              attn_out[std::size_t(r) * q_dim + qh * hd + d] += p * v[std::size_t(kk) * kv_dim + kh * hd + d];
          }
        }
      }
      matmul_cpu(attn_out.data(), w.wo.data(), nullptr, rows, sp.hidden, q_dim, delta);
      for (std::size_t i = 0; i < h.size(); ++i) h[i] += delta[i];

      rms_norm_cpu(h.data(), w.ln2.data(), rows, sp.hidden, cfg.rms_eps, normed);
      matmul_cpu(normed.data(), w.wg.data(), nullptr, rows, sp.ffn, sp.hidden, gate);
      matmul_cpu(normed.data(), w.wu.data(), nullptr, rows, sp.ffn, sp.hidden, up);
      act.resize(gate.size());
      for (std::size_t i = 0; i < gate.size(); ++i) {
        const double g = gate[i];
        act[i] = (g / (1.0 + std::exp(-g))) * up[i];
      }
      matmul_cpu(act.data(), w.wd.data(), nullptr, rows, sp.hidden, sp.ffn, delta);
      for (std::size_t i = 0; i < h.size(); ++i) h[i] += delta[i];
    }
    if (apply_final && sp.has_final_norm) {
      std::vector<double> out;
      rms_norm_cpu(h.data(), final_norm.data(), rows, sp.hidden, cfg.rms_eps, out);
      return out;
    }
    return h;
  };

  const std::size_t pins_before = Pinned::total_pinned_bytes();
  {
    te::OpenOptions opts{.precision = te::WeightPrecision::int8, .allow_pin = true, .load_vision = false};
    auto enc = te::open(ckpt_path, tok_dir, opts);
    const te::Config& cfg = te::config(*enc);
    require(cfg.hidden == sp.hidden && cfg.q_heads == sp.q_heads && cfg.kv_heads == sp.kv_heads &&
                cfg.has_qk_norm == sp.has_qk_norm && cfg.has_qkv_bias == sp.has_qkv_bias &&
                cfg.mrope_interleaved == sp.mrope_interleaved,
            std::string(sp.name) + ": Config::load mismatch");

    const auto gpu_3d_norm = te::encode(
        *enc, {.ids = ids, .positions = pos3d, .apply_final_norm = true}, stream);
    const auto ref_3d_norm = cpu_forward(cfg, pos3d, true);
    const double cos_3d_norm = cosine_bf16_vs_f64(gpu_3d_norm, ref_3d_norm);
    const auto p_3d_norm = test_gpu::compare_parity(gpu_3d_norm.data(), ref_3d_norm.data(), ref_3d_norm.size(), true);

    const auto gpu_3d_raw = te::encode(
        *enc, {.ids = ids, .positions = pos3d, .apply_final_norm = false}, stream);
    const auto ref_3d_raw = cpu_forward(cfg, pos3d, false);
    const double cos_3d_raw = cosine_bf16_vs_f64(gpu_3d_raw, ref_3d_raw);
    const auto p_3d_raw = test_gpu::compare_parity(gpu_3d_raw.data(), ref_3d_raw.data(), ref_3d_raw.size(), true);

    std::vector<float> pos1d(std::size_t(3) * rows);
    for (int a = 0; a < 3; ++a)
      for (int r = 0; r < rows; ++r) pos1d[std::size_t(a) * rows + r] = float(r);
    const auto gpu_1d = te::encode(*enc, {.ids = ids, .apply_final_norm = true}, stream);
    const auto ref_1d = cpu_forward(cfg, pos1d, true);
    const double cos_1d = cosine_bf16_vs_f64(gpu_1d, ref_1d);
    const auto p_1d = test_gpu::compare_parity(gpu_1d.data(), ref_1d.data(), ref_1d.size(), true);

    std::printf("  [PASS] %-14s hidden=%d q=%d kv=%d qk_norm=%d qkv_bias=%d mrope=%s | cos=%.6f/%.6f/%.6f rel_l2=%.3e/%.3e/%.3e max=%.3e/%.3e/%.3e rms=%.4f/%.4f/%.4f\n",
                sp.name, sp.hidden, sp.q_heads, sp.kv_heads, int(sp.has_qk_norm), int(sp.has_qkv_bias),
                sp.mrope_interleaved ? "interleaved" : "contiguous", cos_3d_norm, cos_3d_raw, cos_1d,
                p_3d_norm.rel_l2, p_3d_raw.rel_l2, p_1d.rel_l2, p_3d_norm.max_abs, p_3d_raw.max_abs, p_1d.max_abs,
                p_3d_norm.rms_ratio, p_3d_raw.rms_ratio, p_1d.rms_ratio);
    auto require_parity = [&](double cos, const test_gpu::Parity& p, const char* tag) {
      require(cos >= 0.9999 && p.rel_l2 < 5e-3 && p.max_abs < 5e-2 && p.rms_ratio >= 0.99 && p.rms_ratio <= 1.01,
              std::string(sp.name) + " " + tag + ": BF16 parity failed");
    };
    require_parity(cos_3d_norm, p_3d_norm, "3d_norm");
    require_parity(cos_3d_raw, p_3d_raw, "3d_raw");
    require_parity(cos_1d, p_1d, "1d");
  }
  require(Pinned::total_pinned_bytes() == pins_before,
          std::string(sp.name) + ": Pinned::total_pinned_bytes() leaked after Encoder close");
}

double check_finite_rms(const std::vector<__nv_bfloat16>& states, std::size_t expected_len, const char* label) {
  require(states.size() == expected_len, std::string(label) + ": output shape mismatch");
  double norm_sq = 0.0;
  for (const __nv_bfloat16& v : states) {
    const float f = bf16::to_f32(v);
    require(std::isfinite(f), std::string(label) + ": non-finite hidden state");
    norm_sq += double(f) * double(f);
  }
  require(norm_sq > 1.0, std::string(label) + ": degenerate zero hidden states");
  return std::sqrt(norm_sq / double(states.size()));
}

void run_real_checkpoint_smoke(const fs::path& ckpt, const fs::path& tok_dir, const char* label, int want_hidden,
                               int want_vblocks, cudaStream_t stream) {
  if (!fs::is_regular_file(ckpt)) return;
  const std::size_t pins_before = Pinned::total_pinned_bytes();
  {
    auto enc = te::open(ckpt, tok_dir, {.load_vision = false});
    const te::Config& cfg = te::config(*enc);
    require(cfg.hidden == want_hidden && cfg.vision_blocks == want_vblocks,
            std::string(label) + ": real checkpoint Config::load mismatch");
    const auto ids =
        te::tokenizer(*enc).encode("A sharp photograph of a red ceramic espresso cup on a marble counter.", true);
    const auto states = te::encode(*enc, {.ids = ids, .apply_final_norm = true}, stream);
    const double rms = check_finite_rms(states, ids.size() * std::size_t(cfg.hidden), label);
    std::printf("  [PASS] %-14s text-only (load_vision=false) hidden=%d layers=%d rows=%zu rms=%.3f\n", label,
                cfg.hidden, cfg.layers, ids.size(), rms);
  }
  require(Pinned::total_pinned_bytes() == pins_before,
          std::string(label) + ": pinned bytes leaked after text-only Encoder close");

  {
    auto enc = te::open(ckpt, tok_dir, {.load_vision = true});
    const te::Config& cfg = te::config(*enc);
    const auto& tok = te::tokenizer(*enc);
    std::vector<std::uint8_t> rgb(std::size_t(128) * 128 * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = std::uint8_t((i * 37) % 256);
    const te::Picture pic{rgb.data(), 128, 128, {}};
    te::Tokens t;
    std::vector<std::pair<int, int>> spans;
    te::append_text(t, tok, "Describe: ");
    te::append_vision(t, tok, pic.h, pic.w, cfg.patch_size, cfg.spatial_merge, spans);
    te::append_text(t, tok, " in detail.");
    te::fill_positions(t, spans, 0, 0.f, cfg.spatial_merge);
    const std::pair<int, int> vspan{spans[0].first, spans[0].first + spans[0].second};
    const auto states = te::encode(
        *enc,
        {.ids = t.ids,
         .positions = t.positions,
         .pictures = std::span(&pic, 1),
         .grids = t.grids,
         .vision_spans = std::span(&vspan, 1),
         .apply_final_norm = true},
        stream);
    const double rms = check_finite_rms(states, t.ids.size() * std::size_t(cfg.hidden), label);
    std::printf("  [PASS] %-14s multimodal (vblocks=%d vhidden=%d vhd=%d) rows=%zu rms=%.3f\n", label,
                cfg.vision_blocks, cfg.vision_hidden, cfg.vision_head_dim, t.ids.size(), rms);
  }
  require(Pinned::total_pinned_bytes() == pins_before,
          std::string(label) + ": pinned bytes leaked after multimodal Encoder close");
}

}

int main() {
  return test_gpu::run("text_encoder_bf16_parity", [] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const fs::path tok_dir = check::repo("native/assets/qwen2-tokenizer");

    run_synth_bf16_parity(
        {.name = "qwen25vl_7b_bf16",
         .lm_prefix = "model.language_model.",
         .layers = 2,
         .vocab = 16,
         .hidden = 3584,
         .q_heads = 28,
         .kv_heads = 4,
         .ffn = 1024,
         .has_qk_norm = false,
         .has_qkv_bias = true,
         .has_final_norm = true,
         .rope_theta = 1e6f,
         .mrope_section = {16, 24, 24},
         .mrope_interleaved = false,
         .write_config_json = true},
        tok_dir, stream);

    run_synth_bf16_parity(
        {.name = "qwen3vl_4b_bf16",
         .lm_prefix = "model.",
         .layers = 2,
         .vocab = 16,
         .hidden = 2560,
         .q_heads = 20,
         .kv_heads = 4,
         .ffn = 1024,
         .has_qk_norm = true,
         .has_qkv_bias = false,
         .has_final_norm = true,
         .rope_theta = 5e6f,
         .mrope_section = {24, 20, 20},
         .mrope_interleaved = true,
         .write_config_json = false},
        tok_dir, stream);

    const fs::path models = check::models_dir();
    run_real_checkpoint_smoke(models / "text_encoders/qwen3vl_4b_int8_convrot.safetensors", tok_dir, "qwen3vl_4b_real",
                              2560, 24, stream);
    run_real_checkpoint_smoke(models / "text_encoders/qwen3vl_8b_int8_convrot.safetensors", tok_dir, "qwen3vl_8b_real",
                              4096, 27, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    require(Pinned::total_pinned_bytes() == 0, "final Pinned::total_pinned_bytes() != 0");
  });
}
