#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/conv/conv1d.h"
#include "models/h3/kernels/audio_vae_kernels.cuh"
#include "common/gpu_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

void check_f32_close(const std::vector<float>& got, const std::vector<double>& ref, double tol, const std::string& tag) {
  require(got.size() == ref.size(), tag + ": size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    require(std::isfinite(got[i]), tag + ": non-finite output");
    worst = std::max(worst, std::abs(double(got[i]) - ref[i]));
  }
  require(worst <= tol, tag + ": max_abs=" + std::to_string(worst) + " > " + std::to_string(tol));
}

void test_stem_gate_latent_unnorm_post(Rng& rng, cudaStream_t stream) {
  constexpr int length = 37, cols = 32, pad = 4;
  std::vector<float> wave(sz(audio_vae::k_streams, length)), weight(sz(7, cols)), bias(sz(cols));
  for (float& v : wave) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : weight) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  for (float& v : bias) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);

  const DeviceBuf<float> wave_d(wave), weight_d(weight), bias_d(bias);
  audio_vae::Act y_act{nullptr, length, cols, pad};
  DeviceBuf<float> y_d(y_act.floats());
  CUDA_CHECK(cudaMemsetAsync(y_d.ptr, 0, y_d.bytes(), stream));
  y_act.data = y_d.ptr;
  audio_vae::launch_stem(wave_d.ptr, length, weight_d.ptr, bias_d.ptr, y_act, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto y_h = y_d.download(stream);
  audio_vae::Act y_host{const_cast<float*>(y_h.data()), length, cols, pad};
  for (int s = 0; s < audio_vae::k_streams; ++s) {
    for (int t = 0; t < length; ++t) {
      for (int o = 0; o < cols; ++o) {
        double ref = double(bias[sz(o)]);
        for (int j = 0; j < 7; ++j) {
          const int at = t + j - 3;
          if (at >= 0 && at < length) ref += double(weight[sz(j, cols) + sz(o)]) * double(wave[sz(s, length) + sz(at)]);
        }
        require(std::abs(double(y_host.at(s, t)[o]) - ref) < 1e-4, "audio_vae launch_stem mismatch");
      }
    }
  }

  constexpr int gate_rows = 13;
  std::vector<float> gu(sz(gate_rows, 4 * audio_vae::k_channels));
  for (float& v : gu) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  const DeviceBuf<float> gu_d(gu);
  DeviceBuf<float> gy_d(sz(gate_rows, 2 * audio_vae::k_channels));
  audio_vae::launch_gate(gu_d.ptr, gy_d.ptr, gy_d.count, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> gy_ref(gy_d.count);
  for (int r = 0; r < gate_rows; ++r) {
    for (int c = 0; c < 2 * audio_vae::k_channels; ++c) {
      const double g = double(gu[sz(r, 4 * audio_vae::k_channels) + sz(c)]);
      const double u = double(gu[sz(r, 4 * audio_vae::k_channels) + sz(2 * audio_vae::k_channels + c)]);
      gy_ref[sz(r, 2 * audio_vae::k_channels) + sz(c)] =
          0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    }
  }
  check_f32_close(gy_d.download(stream), gy_ref, 1e-4, "audio_vae launch_gate");

  constexpr int steps = 17;
  std::vector<float> z(sz(audio_vae::k_streams * steps, audio_vae::k_channels)), mean(audio_vae::k_channels),
      stdv(audio_vae::k_channels);
  for (float& v : z) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : mean) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  for (float& v : stdv) v = static_cast<float>(0.5 + rng.uniform());
  const DeviceBuf<float> z_d(z), mean_d(mean), stdv_d(stdv);
  DeviceBuf<float> lat_d(z.size()), round_d(z.size());
  audio_vae::launch_latent(z_d.ptr, mean_d.ptr, stdv_d.ptr, lat_d.ptr, steps, stream);
  audio_vae::launch_unnorm(lat_d.ptr, mean_d.ptr, stdv_d.ptr, round_d.ptr, steps, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> z_ref(z.begin(), z.end());
  check_f32_close(round_d.download(stream), z_ref, 1e-5, "audio_vae latent/unnorm round-trip");

  constexpr int post_rows = 41, post_pad = 4;
  audio_vae::Act post_act{nullptr, post_rows, 8, post_pad};
  std::vector<float> post_x(post_act.floats(), 0.0f), post_w(sz(8, 7));
  audio_vae::Act post_x_h{post_x.data(), post_rows, 8, post_pad};
  for (int s = 0; s < audio_vae::k_streams; ++s)
    for (int t = 0; t < post_rows; ++t)
      for (int c = 0; c < 8; ++c) post_x_h.at(s, t)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : post_w) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  const DeviceBuf<float> px_d(post_x), pw_d(post_w);
  DeviceBuf<float> pcm_d(sz(post_rows, audio_vae::k_streams));
  post_act.data = const_cast<float*>(px_d.ptr);
  audio_vae::launch_conv_post(post_act, pw_d.ptr, pcm_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> pcm_ref(sz(post_rows, audio_vae::k_streams));
  for (int s = 0; s < audio_vae::k_streams; ++s) {
    for (int t = 0; t < post_rows; ++t) {
      double acc = 0.0;
      for (int c = 0; c < 8; ++c)
        for (int tap = 0; tap < 7; ++tap) acc += double(post_x_h.at(s, t + tap - 3)[c]) * double(post_w[sz(c, 7) + sz(tap)]);
      pcm_ref[sz(t, audio_vae::k_streams) + sz(s)] = std::clamp(acc, -1.0, 1.0);
    }
  }
  check_f32_close(pcm_d.download(stream), pcm_ref, 1e-4, "audio_vae launch_conv_post");
}

void test_attention(Rng& rng, cudaStream_t stream) {
  constexpr int steps = 9;
  std::vector<float> qkv(sz(audio_vae::k_streams * steps, 3 * audio_vae::k_width));
  for (float& v : qkv) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  const DeviceBuf<float> qkv_d(qkv);
  DeviceBuf<float> pooled_d(sz(audio_vae::k_streams * steps, audio_vae::k_channels));
  pooled_d.poison_nan(stream);
  audio_vae::launch_attention(qkv_d.ptr, pooled_d.ptr, steps, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<double> ref(pooled_d.count, 0.0);
  for (int s = 0; s < audio_vae::k_streams; ++s) {
    for (int n = 0; n < steps; ++n) {
      std::vector<double> total(audio_vae::k_head_dim, 0.0);
      const float* q_row = qkv.data() + (sz(s, steps) + sz(n)) * sz(3 * audio_vae::k_width);
      for (int h = 0; h < audio_vae::k_heads; ++h) {
        std::vector<double> sc(sz(n + 1), 0.0);
        double mx = -1e30;
        for (int j = 0; j <= n; ++j) {
          const float* k_row =
              qkv.data() + (sz(s, steps) + sz(j)) * sz(3 * audio_vae::k_width) + audio_vae::k_width + h * audio_vae::k_head_dim;
          double dot = 0.0;
          for (int e = 0; e < audio_vae::k_head_dim; ++e) dot += double(q_row[h * audio_vae::k_head_dim + e]) * double(k_row[e]);
          sc[sz(j)] = dot * 0.0625;
          mx = std::max(mx, sc[sz(j)]);
        }
        double denom = 0.0;
        for (int j = 0; j <= n; ++j) {
          sc[sz(j)] = std::exp(sc[sz(j)] - mx);
          denom += sc[sz(j)];
        }
        for (int d = 0; d < audio_vae::k_head_dim; ++d) {
          double out = 0.0;
          for (int j = 0; j <= n; ++j) {
            const float* v_row = qkv.data() + (sz(s, steps) + sz(j)) * sz(3 * audio_vae::k_width) +
                                 2 * audio_vae::k_width + h * audio_vae::k_head_dim;
            out += sc[sz(j)] * double(v_row[d]);
          }
          total[sz(d)] += out / denom;
        }
      }
      for (int c = 0; c < audio_vae::k_channels; ++c) {
        double sum8 = 0.0;
        for (int i = 0; i < 8; ++i) sum8 += total[sz(c * 8 + i)];
        ref[(sz(s, steps) + sz(n)) * sz(audio_vae::k_channels) + sz(c)] = sum8 / double(audio_vae::k_heads * 8);
      }
    }
  }
  check_f32_close(pooled_d.download(stream), ref, 1e-4, "audio_vae launch_attention");

  const std::string smem_err = check::error_of([&] { audio_vae::launch_attention(qkv_d.ptr, pooled_d.ptr, 1000000, stream); });
  require(!smem_err.empty(), "launch_attention must reject steps exceeding dynamic SMEM");
}

void test_alias_free_snake_and_combine(Rng& rng, cudaStream_t stream) {
  std::vector<float> uf(12), df(12);
  for (float& v : uf) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  for (float& v : df) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  const DeviceBuf<float> uf_d(uf), df_d(df);

  for (int cols : {4, 8, 16, 32}) {
    constexpr int rows = 37, pad = 4;
    audio_vae::Act x_act{nullptr, rows, cols, pad};
    std::vector<float> x_h(x_act.floats(), 0.0f), alpha(sz(cols)), inv_beta(sz(cols));
    audio_vae::Act x_view{x_h.data(), rows, cols, pad};
    for (int s = 0; s < audio_vae::k_streams; ++s)
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) x_view.at(s, r)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
    for (float& v : alpha) v = static_cast<float>(0.5 + rng.uniform());
    for (float& v : inv_beta) v = static_cast<float>(0.25 + rng.uniform());

    const DeviceBuf<float> x_d(x_h), a_d(alpha), ib_d(inv_beta);
    DeviceBuf<float> y_d(x_act.floats());
    CUDA_CHECK(cudaMemsetAsync(y_d.ptr, 0, y_d.bytes(), stream));
    x_act.data = const_cast<float*>(x_d.ptr);
    audio_vae::Act y_act{y_d.ptr, rows, cols, pad};

    audio_vae::launch_alias_free_snake(x_act, uf_d.ptr, df_d.ptr, a_d.ptr, ib_d.ptr, y_act, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto y_h = y_d.download(stream);
    audio_vae::Act y_view{const_cast<float*>(y_h.data()), rows, cols, pad};

    const int up_rows = rows * 2;
    for (int s = 0; s < audio_vae::k_streams; ++s) {
      for (int c = 0; c < cols; ++c) {
        std::vector<double> up(sz(up_rows), 0.0);
        for (int u = 0; u < up_rows; ++u) {
          const int q = u >> 1;
          double sum = 0.0;
          if ((u & 1) == 0) {
            for (int idx = 0; idx < 6; ++idx) {
              const int f = 2 * idx + 1;
              const int row = std::clamp(q + (5 - f) / 2, 0, rows - 1);
              sum += double(x_view.at(s, row)[c]) * double(uf[sz(f)]);
            }
          } else {
            for (int idx = 0; idx < 6; ++idx) {
              const int row = std::clamp(q + 3 - idx, 0, rows - 1);
              sum += double(x_view.at(s, row)[c]) * double(uf[sz(2 * idx)]);
            }
          }
          const double val = sum * 2.0;
          const double sn = std::sin(double(alpha[sz(c)]) * val);
          up[sz(u)] = val + sn * sn * double(inv_beta[sz(c)]);
        }
        for (int r = 0; r < rows; ++r) {
          double out = 0.0;
          for (int f = 0; f < 12; ++f) {
            const int u = std::clamp(2 * r - 5 + f, 0, up_rows - 1);
            out += up[sz(u)] * double(df[sz(f)]);
          }
          require(std::abs(double(y_view.at(s, r)[c]) - out) < 2e-4,
                  "alias_free_snake mismatch cols=" + std::to_string(cols));
        }
      }
    }

    // Aliasing guard
    const std::string alias_err =
        check::error_of([&] { audio_vae::launch_alias_free_snake(x_act, uf_d.ptr, df_d.ptr, a_d.ptr, ib_d.ptr, x_act, stream); });
    require(!alias_err.empty(), "alias_free_snake must reject x.data == y.data");

    if (cols == 32) {
      DeviceBuf<float> z_d(x_act.floats());
      audio_vae::Act z_act{z_d.ptr, rows, cols, pad};
      audio_vae::launch_scale_act(x_act, 0.5f, z_act, stream);
      audio_vae::launch_add_act(x_act, z_act, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto z_h = z_d.download(stream);
      audio_vae::Act z_view{const_cast<float*>(z_h.data()), rows, cols, pad};
      for (int s = 0; s < audio_vae::k_streams; ++s)
        for (int r = 0; r < rows; ++r)
          for (int c = 0; c < cols; ++c)
            require(std::abs(double(z_view.at(s, r)[c]) - 1.5 * double(x_view.at(s, r)[c])) < 1e-5,
                    "audio_vae scale/add_act mismatch");
    }
  }
}

void test_conv1d_and_transpose1d(Rng& rng, cudaStream_t stream) {
  constexpr int in_rows = 29, in_ch = 16, out_ch = 24, taps = 7, dilation = 3, stride = 1, pad = 9, halo = 16;
  const kernels::Conv1dParams p{
      .in_ch = in_ch, .out_ch = out_ch, .taps = taps, .stride = stride, .dilation = dilation, .pad = pad};
  const int out_rows = p.out_rows(in_rows);
  require(out_rows == in_rows, "expected same-length dilated conv1d");

  kernels::Seq1d x_seq{nullptr, in_rows, in_ch, halo, 2};
  kernels::Seq1d y_seq{nullptr, out_rows, out_ch, halo, 2};
  std::vector<float> x_h(x_seq.floats(), 0.0f);
  kernels::Seq1d x_view{x_h.data(), in_rows, in_ch, halo, 2};
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < in_rows; ++r)
      for (int c = 0; c < in_ch; ++c) x_view.at(s, r)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);

  std::vector<float> w_raw(sz(out_ch * in_ch, taps)), w_packed(sz(out_ch * in_ch, taps)), bias(sz(out_ch));
  for (float& v : w_raw) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  for (float& v : bias) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  kernels::pack_conv1d_weight(w_raw.data(), w_packed.data(), out_ch, in_ch, taps, false);

  const DeviceBuf<float> x_d(x_h), w_d(w_packed), b_d(bias);
  DeviceBuf<float> y_d(y_seq.floats());
  DeviceBuf<std::uint8_t> ws_d(std::size_t(4) << 20);
  x_seq.data = const_cast<float*>(x_d.ptr);
  y_seq.data = y_d.ptr;
  kernels::zero_seq1d_halos(x_seq, stream);
  kernels::zero_seq1d_halos(y_seq, stream);
  kernels::conv1d(x_seq, w_d.ptr, b_d.ptr, p, y_seq, ws_d.ptr, ws_d.bytes(), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto y_h = y_d.download(stream);
  kernels::Seq1d y_view{const_cast<float*>(y_h.data()), out_rows, out_ch, halo, 2};
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < out_rows; ++t) {
      for (int oc = 0; oc < out_ch; ++oc) {
        double acc = double(bias[sz(oc)]);
        for (int k = 0; k < taps; ++k) {
          const int ti = t * stride - pad + k * dilation;
          if (ti >= 0 && ti < in_rows) {
            for (int ic = 0; ic < in_ch; ++ic)
              acc += double(x_view.at(s, ti)[ic]) * double(w_raw[(sz(oc, in_ch) + sz(ic)) * sz(taps) + sz(k)]);
          }
        }
        require(std::abs(double(y_view.at(s, t)[oc]) - acc) < 2e-4, "kernels::conv1d dilated mismatch");
      }
    }
  }

  // conv_transpose1d stride=4
  constexpr int tr_in = 7, tr_ic = 16, tr_oc = 8, tr_taps = 8, tr_stride = 4, tr_pad = 2;
  const kernels::Conv1dParams tp{.in_ch = tr_ic, .out_ch = tr_oc, .taps = tr_taps, .stride = tr_stride, .pad = tr_pad};
  const int tr_out = tp.transpose_out_rows(tr_in);
  kernels::Seq1d tx_seq{nullptr, tr_in, tr_ic, halo, 2};
  kernels::Seq1d ty_seq{nullptr, tr_out, tr_oc, halo, 2};
  std::vector<float> tx_h(tx_seq.floats(), 0.0f), tw_raw(sz(tr_ic * tr_oc, tr_taps)), tw_packed(sz(tr_ic * tr_oc, tr_taps)),
      tb_h(sz(tr_oc));
  kernels::Seq1d tx_view{tx_h.data(), tr_in, tr_ic, halo, 2};
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < tr_in; ++r)
      for (int c = 0; c < tr_ic; ++c) tx_view.at(s, r)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : tw_raw) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  for (float& v : tb_h) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  kernels::pack_conv1d_weight(tw_raw.data(), tw_packed.data(), tr_oc, tr_ic, tr_taps, true);
  const DeviceBuf<float> tx_d(tx_h), tw_d(tw_packed), tb_d(tb_h);
  DeviceBuf<float> ty_d(ty_seq.floats());
  tx_seq.data = const_cast<float*>(tx_d.ptr);
  ty_seq.data = ty_d.ptr;
  kernels::zero_seq1d_halos(tx_seq, stream);
  kernels::zero_seq1d_halos(ty_seq, stream);
  kernels::conv_transpose1d(tx_seq, tw_d.ptr, tb_d.ptr, tp, ty_seq, ws_d.ptr, ws_d.bytes(), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto ty_h = ty_d.download(stream);
  kernels::Seq1d ty_view{const_cast<float*>(ty_h.data()), tr_out, tr_oc, halo, 2};
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < tr_out; ++t) {
      for (int oc = 0; oc < tr_oc; ++oc) {
        double acc = double(tb_h[sz(oc)]);
        for (int k = 0; k < tr_taps; ++k) {
          const int num = t + tr_pad - k;
          if (num >= 0 && (num % tr_stride) == 0) {
            const int ti = num / tr_stride;
            if (ti < tr_in) {
              for (int ic = 0; ic < tr_ic; ++ic)
                acc += double(tx_view.at(s, ti)[ic]) * double(tw_raw[(sz(ic, tr_oc) + sz(oc)) * sz(tr_taps) + sz(k)]);
            }
          }
        }
        require(std::abs(double(ty_view.at(s, t)[oc]) - acc) < 2e-4, "kernels::conv_transpose1d mismatch");
      }
    }
  }
}

double goertzel_power(const std::vector<double>& seg, double freq_hz, double sr_hz) {
  constexpr double k_two_pi = 6.28318530717958647692;
  const double w = k_two_pi * freq_hz / sr_hz;
  const double coeff = 2.0 * std::cos(w);
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (double x : seg) {
    s0 = x + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  return s1 * s1 + s2 * s2 - coeff * s1 * s2;
}

struct WelchCombStats {
  double comb_power = 0.0;
  double base_power = 0.0;
  double tone_440_power = 0.0;
  double comb_db = 0.0;
  double tone_440_db = 0.0;
};

WelchCombStats compute_welch_40hz_comb(const std::vector<float>& pcm_mono, int sr = audio_vae::k_sample_rate,
                                       int nfft = 8000) {
  constexpr double k_two_pi = 6.28318530717958647692;
  require(int(pcm_mono.size()) >= nfft, "Welch-PSD requires >= NFFT samples");
  const int hop = nfft / 2;
  std::vector<double> win(sz(nfft));
  double w_norm = 0.0;
  for (int i = 0; i < nfft; ++i) {
    win[sz(i)] = 0.5 - 0.5 * std::cos(k_two_pi * double(i) / double(nfft - 1));
    w_norm += win[sz(i)] * win[sz(i)];
  }
  std::vector<double> comb_acc(10, 0.0), base_acc(10, 0.0);
  double p440_acc = 0.0, p420_acc = 0.0;
  int nseg = 0;
  std::vector<double> seg(sz(nfft));
  for (int start = 0; start + nfft <= int(pcm_mono.size()); start += hop) {
    for (int i = 0; i < nfft; ++i) seg[sz(i)] = double(pcm_mono[sz(start + i)]) * win[sz(i)];
    for (int k = 0; k < 10; ++k) {
      comb_acc[sz(k)] += goertzel_power(seg, 40.0 * double(k + 1), double(sr)) / w_norm;
      base_acc[sz(k)] += goertzel_power(seg, 40.0 * double(k) + 20.0, double(sr)) / w_norm;
    }
    p440_acc += goertzel_power(seg, 440.0, double(sr)) / w_norm;
    p420_acc += goertzel_power(seg, 420.0, double(sr)) / w_norm;
    ++nseg;
  }
  double comb_sum = 0.0, base_sum = 0.0;
  for (int k = 0; k < 10; ++k) {
    comb_sum += comb_acc[sz(k)] / double(nseg);
    base_sum += base_acc[sz(k)] / double(nseg);
  }
  const double comb_p = comb_sum / 10.0;
  const double base_p = base_sum / 10.0;
  const double p440 = p440_acc / double(nseg);
  const double p420 = p420_acc / double(nseg);
  return {
      comb_p,
      base_p,
      p440,
      10.0 * std::log10((comb_p + 1e-20) / (base_p + 1e-20)),
      10.0 * std::log10((p440 + 1e-20) / (p420 + 1e-20)),
  };
}

void test_decode_40hz_comb_welch_oracle(Rng& rng, cudaStream_t stream) {
  constexpr int k_steps = 48;
  constexpr int k_samples = k_steps * audio_vae::k_step_samples;
  static_assert(k_steps >= 40 && k_samples >= 32000);
  constexpr int k_ch = 8;
  constexpr int k_halo = audio_vae::k_halo;
  constexpr int k_up_rates[7] = {5, 5, 2, 2, 2, 2, 2};
  constexpr int k_up_kernels[7] = {9, 9, 4, 4, 4, 4, 4};
  constexpr float k_tri9[9] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f, 0.8f, 0.6f, 0.4f, 0.2f};
  constexpr float k_tri4[4] = {0.25f, 0.75f, 0.75f, 0.25f};
  constexpr float k_up_filt[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  constexpr float k_dn_filt[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  std::vector<DeviceBuf<float>> up_w, up_b;
  for (int i = 0; i < 7; ++i) {
    const int taps = k_up_kernels[i];
    const float* tri = (taps == 9) ? k_tri9 : k_tri4;
    std::vector<float> raw(sz(k_ch * k_ch, taps), 0.0f), packed(sz(k_ch * k_ch, taps), 0.0f);
    for (int c = 0; c < k_ch; ++c)
      for (int t = 0; t < taps; ++t) raw[(sz(c, k_ch) + sz(c)) * sz(taps) + sz(t)] = tri[t];
    kernels::pack_conv1d_weight(raw.data(), packed.data(), k_ch, k_ch, taps, true);
    up_w.emplace_back(packed);
    up_b.emplace_back(std::vector<float>(sz(k_ch), 0.0f));
  }

  std::vector<float> post_w(sz(k_ch, 7), 0.0f);
  post_w[sz(0, 7) + 3] = 1.0f;
  const DeviceBuf<float> d_post_w(post_w);
  const DeviceBuf<float> d_uf(std::vector<float>(k_up_filt, k_up_filt + 12));
  const DeviceBuf<float> d_df(std::vector<float>(k_dn_filt, k_dn_filt + 12));
  const DeviceBuf<float> d_alpha(std::vector<float>(sz(k_ch), 0.2f));
  const DeviceBuf<float> d_inv_beta(std::vector<float>(sz(k_ch), 0.0f));
  DeviceBuf<std::uint8_t> ws_d(std::size_t(8) << 20);

  auto run_chain = [&](const std::vector<float>& lat_ch0, int n_steps) -> std::vector<float> {
    const int n_out = n_steps * audio_vae::k_step_samples;
    const std::size_t max_floats = audio_vae::Act{nullptr, n_out, k_ch, k_halo}.floats();
    DeviceBuf<float> buf_a(max_floats), buf_b(max_floats);
    std::vector<float> init_h(audio_vae::Act{nullptr, n_steps, k_ch, k_halo}.floats(), 0.0f);
    audio_vae::Act init_v{init_h.data(), n_steps, k_ch, k_halo};
    for (int s = 0; s < audio_vae::k_streams; ++s)
      for (int t = 0; t < n_steps; ++t) init_v.at(s, t)[0] = lat_ch0[sz(t)];
    CUDA_CHECK(cudaMemsetAsync(buf_a.ptr, 0, buf_a.bytes(), stream));
    CUDA_CHECK(cudaMemcpyAsync(buf_a.ptr, init_h.data(), init_h.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    float* cur_ptr = buf_a.ptr;
    float* nxt_ptr = buf_b.ptr;
    int rows = n_steps;
    for (int i = 0; i < 7; ++i) {
      const int next_rows = rows * k_up_rates[i];
      kernels::Seq1d x_seq{cur_ptr, rows, k_ch, k_halo, audio_vae::k_streams};
      kernels::Seq1d y_seq{nxt_ptr, next_rows, k_ch, k_halo, audio_vae::k_streams};
      kernels::zero_seq1d_halos(x_seq, stream);
      CUDA_CHECK(cudaMemsetAsync(nxt_ptr, 0, y_seq.floats() * sizeof(float), stream));
      const kernels::Conv1dParams tp{k_ch, k_ch, k_up_kernels[i], k_up_rates[i], 1,
                                     (k_up_kernels[i] - k_up_rates[i]) / 2, 1, false, false};
      kernels::conv_transpose1d(x_seq, up_w[sz(i)].ptr, up_b[sz(i)].ptr, tp, y_seq, ws_d.ptr, ws_d.bytes(), stream);
      std::swap(cur_ptr, nxt_ptr);
      rows = next_rows;
    }
    audio_vae::Act cur_act{cur_ptr, rows, k_ch, k_halo};
    audio_vae::Act post_act{nxt_ptr, rows, k_ch, k_halo};
    CUDA_CHECK(cudaMemsetAsync(nxt_ptr, 0, post_act.floats() * sizeof(float), stream));
    audio_vae::launch_alias_free_snake(cur_act, d_uf.ptr, d_df.ptr, d_alpha.ptr, d_inv_beta.ptr, post_act, stream);
    DeviceBuf<float> pcm_d(sz(rows, audio_vae::k_streams));
    audio_vae::launch_conv_post(post_act, d_post_w.ptr, pcm_d.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto stereo = pcm_d.download(stream);
    std::vector<float> mono(sz(rows));
    for (int t = 0; t < rows; ++t) mono[sz(t)] = stereo[sz(t, audio_vae::k_streams)];
    return mono;
  };

  // 1) Constant latent: must decode to flat interior DC with zero 40 Hz comb.
  {
    const std::vector<float> lat_const(sz(k_steps), 0.35f);
    const auto mono = run_chain(lat_const, k_steps);
    const std::vector<float> interior(mono.begin() + 1600, mono.end() - 1600);
    double max_drift = 0.0;
    for (float v : interior) max_drift = std::max(max_drift, std::fabs(double(v) - 0.35));
    const auto st = compute_welch_40hz_comb(interior);
    std::printf("  [40Hz-oracle] constant  n=%zu max_dc_drift=%.3e comb_p=%.3e\n", interior.size(), max_drift,
                st.comb_power);
    require(max_drift < 1e-4 && st.comb_power < 1e-8,
            "audio_vae decode constant latent leaked 40 Hz comb: max_drift=" + std::to_string(max_drift) +
                " comb_p=" + std::to_string(st.comb_power));
  }

  // 2) Pink noise (1/f filtered latent across 48 hops): no 40 Hz comb spike.
  std::vector<float> pink(sz(k_steps));
  {
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    for (int t = 0; t < k_steps; ++t) {
      const double w = rng.uniform() * 2.0 - 1.0;
      b0 = 0.997 * b0 + w * 0.029;
      b1 = 0.985 * b1 + w * 0.032;
      b2 = 0.950 * b2 + w * 0.048;
      pink[sz(t)] = static_cast<float>(std::clamp(1.2 * (b0 + b1 + b2 + w * 0.12), -0.8, 0.8));
    }
    const auto mono = run_chain(pink, k_steps);
    const std::vector<float> interior(mono.begin() + 1600, mono.end() - 1600);
    const auto st = compute_welch_40hz_comb(interior);
    std::printf("  [40Hz-oracle] pink      n=%zu comb_40_400=%+.2f dB\n", interior.size(), st.comb_db);
    require(st.comb_db < 6.0, "audio_vae decode pink noise showed 40 Hz comb spike: " + std::to_string(st.comb_db));
  }

  // 3) 440 Hz sine through alias_free_snake + conv_post at 32 kHz (38,400 samples): clean tone, zero 40 Hz comb.
  {
    audio_vae::Act sine_act{nullptr, k_samples, k_ch, k_halo};
    std::vector<float> sine_h(sine_act.floats(), 0.0f);
    audio_vae::Act sv{sine_h.data(), k_samples, k_ch, k_halo};
    for (int s = 0; s < audio_vae::k_streams; ++s)
      for (int t = 0; t < k_samples; ++t)
        sv.at(s, t)[0] = 0.5f * std::sin(6.28318530717958647692f * 440.0f * float(t) / float(audio_vae::k_sample_rate));
    const DeviceBuf<float> d_in(sine_h);
    DeviceBuf<float> d_post(sine_act.floats());
    CUDA_CHECK(cudaMemsetAsync(d_post.ptr, 0, d_post.bytes(), stream));
    sine_act.data = const_cast<float*>(d_in.ptr);
    audio_vae::Act post_act{d_post.ptr, k_samples, k_ch, k_halo};
    audio_vae::launch_alias_free_snake(sine_act, d_uf.ptr, d_df.ptr, d_alpha.ptr, d_inv_beta.ptr, post_act, stream);
    DeviceBuf<float> pcm_d(sz(k_samples, audio_vae::k_streams));
    audio_vae::launch_conv_post(post_act, d_post_w.ptr, pcm_d.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto stereo = pcm_d.download(stream);
    std::vector<float> mono(sz(k_samples));
    for (int t = 0; t < k_samples; ++t) mono[sz(t)] = stereo[sz(t, audio_vae::k_streams)];
    const auto st = compute_welch_40hz_comb(mono);
    const double comb_vs_tone_db = 10.0 * std::log10((st.comb_power + 1e-20) / (st.tone_440_power + 1e-20));
    std::printf("  [40Hz-oracle] sine_440  n=%zu tone_440=%+.2f dB comb_vs_tone=%+.2f dB\n", mono.size(), st.tone_440_db,
                comb_vs_tone_db);
    require(st.tone_440_db > 60.0 && comb_vs_tone_db < -70.0,
            "audio_vae decode 440 Hz sine corrupted or leaked 40 Hz comb");
  }

  // 4) Single-chunk vs multi-chunk halo parity (24-hop core + 8-hop halo across 48 hops = 38,400 samples).
  {
    constexpr int k_core = 24;
    constexpr int k_chunk_halo = 8;
    const auto single = run_chain(pink, k_steps);
    std::vector<float> chunked(sz(k_samples), 0.0f);
    for (int s0 = 0; s0 < k_steps; s0 += k_core) {
      const int s1 = std::min(s0 + k_core, k_steps);
      const int lo = std::max(0, s0 - k_chunk_halo);
      const int hi = std::min(k_steps, s1 + k_chunk_halo);
      const std::vector<float> sub(pink.begin() + lo, pink.begin() + hi);
      const auto sub_pcm = run_chain(sub, hi - lo);
      const std::size_t trim = sz(s0 - lo) * sz(audio_vae::k_step_samples);
      const std::size_t keep = sz(s1 - s0) * sz(audio_vae::k_step_samples);
      std::copy_n(sub_pcm.data() + trim, keep, chunked.data() + sz(s0) * sz(audio_vae::k_step_samples));
    }
    double max_abs = 0.0;
    for (std::size_t i = 0; i < single.size(); ++i)
      max_abs = std::max(max_abs, std::fabs(double(single[i]) - double(chunked[i])));
    std::printf("  [40Hz-oracle] halo_seam n=%zu max_abs=%.3e\n", single.size(), max_abs);
    require(max_abs < 1e-4, "audio_vae single- vs multi-chunk halo mismatch: max_abs=" + std::to_string(max_abs));
  }
}

}  // namespace

int main() {
  return test_gpu::run("audio_vae_conv1d", [] {
    test_gpu::VramScope vram;
    const gpu::Stream stream = gpu::Stream::create(true);
    Rng rng{0x415544494F3144ULL};
    test_stem_gate_latent_unnorm_post(rng, stream.get());
    test_attention(rng, stream.get());
    test_alias_free_snake_and_combine(rng, stream.get());
    test_conv1d_and_transpose1d(rng, stream.get());
    test_decode_40hz_comb_welch_oracle(rng, stream.get());
    vram.check_clean("audio_vae_conv1d");
    std::printf("PASS audio_vae_conv1d: all H3 audio VAE + conv1d GPU kernels verified against FP64 oracle\n");
  });
}
