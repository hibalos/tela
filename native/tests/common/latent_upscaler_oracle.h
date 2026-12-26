#pragma once

#include "core/safetensors.h"
#include "models/h3/video_vae_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace tela::test_oracle {

inline double silu_f64(double v) noexcept { return v / (1.0 + std::exp(-v)); }

inline std::vector<double> conv3d_ndhwc_f64(const std::vector<double>& x, const std::vector<double>& w_co_ci_kt_3_3,
                                            const std::vector<double>& bias, const std::vector<double>* residual,
                                            int frames_in, int frames_out, int h, int w, int c_in, int c_out,
                                            int pad_t, int pad_t_back) {
  (void)pad_t_back;
  std::vector<double> out(std::size_t(frames_out) * h * w * c_out, 0.0);
  for (int to = 0; to < frames_out; ++to) {
    for (int oh = 0; oh < h; ++oh) {
      for (int ow = 0; ow < w; ++ow) {
        for (int co = 0; co < c_out; ++co) {
          double acc = bias.empty() ? 0.0 : bias[std::size_t(co)];
          for (int dt = 0; dt < 3; ++dt) {
            const int ti = to - pad_t + dt;
            if (ti < 0 || ti >= frames_in) continue;
            for (int kh = 0; kh < 3; ++kh) {
              const int ih = oh + kh - 1;
              if (ih < 0 || ih >= h) continue;
              for (int kw = 0; kw < 3; ++kw) {
                const int iw = ow + kw - 1;
                if (iw < 0 || iw >= w) continue;
                const std::size_t x_off = ((std::size_t(ti) * h + ih) * w + iw) * c_in;
                for (int ci = 0; ci < c_in; ++ci) {
                  const std::size_t w_idx = ((((std::size_t(co) * c_in + ci) * 3 + dt) * 3 + kh) * 3) + kw;
                  acc += x[x_off + ci] * w_co_ci_kt_3_3[w_idx];
                }
              }
            }
          }
          const std::size_t oi = ((std::size_t(to) * h + oh) * w + ow) * c_out + co;
          if (residual != nullptr) acc += (*residual)[oi];
          out[oi] = acc;
        }
      }
    }
  }
  return out;
}

inline std::vector<double> group_norm_clip_f64(const std::vector<double>& x, const std::vector<double>& weight,
                                               const std::vector<double>& bias, int thw, int channels, int groups,
                                               double eps, bool apply_silu) {
  const int cpg = channels / groups;
  std::vector<double> mean(std::size_t(groups), 0.0);
  std::vector<double> inv_std(std::size_t(groups), 0.0);
  const double n = double(std::size_t(thw) * cpg);
  for (int g = 0; g < groups; ++g) {
    double sum = 0.0;
    for (int p = 0; p < thw; ++p)
      for (int k = 0; k < cpg; ++k) sum += x[std::size_t(p) * channels + g * cpg + k];
    const double mu = sum / n;
    double m2 = 0.0;
    for (int p = 0; p < thw; ++p)
      for (int k = 0; k < cpg; ++k) {
        const double d = x[std::size_t(p) * channels + g * cpg + k] - mu;
        m2 += d * d;
      }
    mean[std::size_t(g)] = mu;
    inv_std[std::size_t(g)] = 1.0 / std::sqrt(m2 / n + eps);
  }
  std::vector<double> out(x.size());
  for (int p = 0; p < thw; ++p) {
    for (int c = 0; c < channels; ++c) {
      const int g = c / cpg;
      const std::size_t idx = std::size_t(p) * channels + c;
      double v = (x[idx] - mean[std::size_t(g)]) * inv_std[std::size_t(g)];
      if (!weight.empty()) v *= weight[std::size_t(c)];
      if (!bias.empty()) v += bias[std::size_t(c)];
      if (apply_silu) v = silu_f64(v);
      out[idx] = v;
    }
  }
  return out;
}

inline std::vector<double> temporal_dwconv_f64(const std::vector<double>& x, const std::vector<double>& w,
                                               const std::vector<double>& b, int t, int hw, int channels, int kt) {
  const int rad = kt / 2;
  std::vector<double> out(std::size_t(t) * hw * channels, 0.0);
  for (int to = 0; to < t; ++to) {
    for (int p = 0; p < hw; ++p) {
      for (int c = 0; c < channels; ++c) {
        double acc = b.empty() ? 0.0 : b[std::size_t(c)];
        for (int dt = 0; dt < kt; ++dt) {
          const int ti = to + dt - rad;
          if (ti < 0 || ti >= t) continue;
          acc += x[(std::size_t(ti) * hw + p) * channels + c] * w[std::size_t(c) * kt + dt];
        }
        out[(std::size_t(to) * hw + p) * channels + c] = acc;
      }
    }
  }
  return out;
}

inline std::vector<double> resize_bilinear_f64(const std::vector<double>& x, int t, int h1, int w1, int h2, int w2,
                                               int channels) {
  std::vector<double> out(std::size_t(t) * h2 * w2 * channels, 0.0);
  const double sy_s = double(h1) / double(h2);
  const double sx_s = double(w1) / double(w2);
  for (int f = 0; f < t; ++f) {
    for (int oy = 0; oy < h2; ++oy) {
      const double sy = std::clamp((double(oy) + 0.5) * sy_s - 0.5, 0.0, double(h1 - 1));
      const int y0 = int(std::floor(sy));
      const int y1 = std::min(y0 + 1, h1 - 1);
      const double fy = sy - double(y0);
      for (int ox = 0; ox < w2; ++ox) {
        const double sx = std::clamp((double(ox) + 0.5) * sx_s - 0.5, 0.0, double(w1 - 1));
        const int x0 = int(std::floor(sx));
        const int x1 = std::min(x0 + 1, w1 - 1);
        const double fx = sx - double(x0);
        const double w00 = (1.0 - fy) * (1.0 - fx);
        const double w01 = (1.0 - fy) * fx;
        const double w10 = fy * (1.0 - fx);
        const double w11 = fy * fx;
        for (int c = 0; c < channels; ++c) {
          const auto at = [&](int y, int ix) { return x[((std::size_t(f) * h1 + y) * w1 + ix) * channels + c]; };
          out[((std::size_t(f) * h2 + oy) * w2 + ox) * channels + c] =
              w00 * at(y0, x0) + w01 * at(y0, x1) + w10 * at(y1, x0) + w11 * at(y1, x1);
        }
      }
    }
  }
  return out;
}

inline std::vector<double> spatial_dwconv3x3_silu_f64(const std::vector<double>& x, const std::vector<double>& w,
                                                      const std::vector<double>& b, int t, int h, int width,
                                                      int channels) {
  std::vector<double> out(std::size_t(t) * h * width * channels, 0.0);
  for (int f = 0; f < t; ++f) {
    for (int oy = 0; oy < h; ++oy) {
      for (int ox = 0; ox < width; ++ox) {
        for (int c = 0; c < channels; ++c) {
          double acc = b.empty() ? 0.0 : b[std::size_t(c)];
          for (int kh = 0; kh < 3; ++kh) {
            const int iy = oy + kh - 1;
            if (iy < 0 || iy >= h) continue;
            for (int kw = 0; kw < 3; ++kw) {
              const int ix = ox + kw - 1;
              if (ix < 0 || ix >= width) continue;
              acc += x[((std::size_t(f) * h + iy) * width + ix) * channels + c] *
                     w[std::size_t(c) * 9 + kh * 3 + kw];
            }
          }
          out[((std::size_t(f) * h + oy) * width + ox) * channels + c] = silu_f64(acc);
        }
      }
    }
  }
  return out;
}

inline std::vector<double> spatial_residual_f64(const std::vector<double>& x, const std::vector<double>& dw_w,
                                                const std::vector<double>& dw_b, const std::vector<double>& pw_w,
                                                const std::vector<double>& pw_b, int t, int h, int width,
                                                int channels) {
  const std::vector<double> dw = spatial_dwconv3x3_silu_f64(x, dw_w, dw_b, t, h, width, channels);
  std::vector<double> out = x;
  const std::size_t thw = std::size_t(t) * h * width;
  for (std::size_t p = 0; p < thw; ++p) {
    for (int co = 0; co < channels; ++co) {
      double acc = pw_b.empty() ? 0.0 : pw_b[std::size_t(co)];
      for (int ci = 0; ci < channels; ++ci) acc += dw[p * channels + ci] * pw_w[std::size_t(co) * channels + ci];
      out[p * channels + co] += acc;
    }
  }
  return out;
}

inline std::vector<double> read_f64(const Safetensors& st, std::string_view name) {
  const std::vector<float> tmp = read_as<float>(st, name);
  return std::vector<double>(tmp.begin(), tmp.end());
}

inline std::vector<double> mini_upscaler_forward_f64(const Safetensors& st, const std::vector<float>& z_cthw, int t,
                                                     int h1, int w1, int h2, int w2, int c, int emb, int kt) {
  constexpr int k_ci = vae::k_latent_channels;
  constexpr int k_groups = 32;
  constexpr double k_eps = 1e-5;
  const std::size_t thw1 = std::size_t(t) * h1 * w1;
  std::vector<double> x_in(thw1 * k_ci);
  for (int ti = 0; ti < t; ++ti)
    for (int yi = 0; yi < h1; ++yi)
      for (int xi = 0; xi < w1; ++xi)
        for (int ch = 0; ch < k_ci; ++ch) {
          const std::size_t pix = (std::size_t(ti) * h1 + yi) * w1 + xi;
          x_in[pix * k_ci + ch] = (double(z_cthw[std::size_t(ch) * thw1 + pix]) - double(vae::k_default_latents_mean[ch])) /
                                  double(vae::k_default_latents_std[ch]);
        }

  const bool has_sr = st.has("spatial_residual.depthwise.weight");
  const double scale = has_sr ? std::sqrt((double(h2) * double(w2)) / (double(h1) * double(w1)))
                              : 0.5 * (double(w2) / double(w1) + double(h2) / double(h1));
  const auto ew0 = read_f64(st, "embed.0.weight"), eb0 = read_f64(st, "embed.0.bias");
  const auto ew2 = read_f64(st, "embed.2.weight"), eb2 = read_f64(st, "embed.2.bias");
  std::vector<double> h0(static_cast<std::size_t>(emb), 0.0);
  for (int i = 0; i < emb; ++i) h0[std::size_t(i)] = silu_f64(ew0[std::size_t(i)] * (scale - 1.0) + eb0[std::size_t(i)]);
  std::vector<double> e_tilde(static_cast<std::size_t>(emb), 0.0);
  for (int i = 0; i < emb; ++i) {
    double acc = eb2[std::size_t(i)];
    for (int j = 0; j < emb; ++j) acc += ew2[std::size_t(i) * emb + j] * h0[std::size_t(j)];
    e_tilde[std::size_t(i)] = silu_f64(acc);
  }

  std::vector<double> x = conv3d_ndhwc_f64(x_in, read_f64(st, "conv_in.weight"), read_f64(st, "conv_in.bias"), nullptr,
                                           t, t, h1, w1, k_ci, c, 1, 1);

  auto run_stage = [&](const char* stage, int h, int w) {
    const int hw = h * w;
    for (int idx = 0;; ++idx) {
      const std::string pfx = std::string(stage) + "." + std::to_string(idx) + ".";
      if (st.has(pfx + "in_layers.0.weight")) {
        auto h1_act = group_norm_clip_f64(x, read_f64(st, pfx + "in_layers.0.weight"),
                                          read_f64(st, pfx + "in_layers.0.bias"), t * hw, c, k_groups, k_eps, true);
        auto h2_act = conv3d_ndhwc_f64(h1_act, read_f64(st, pfx + "in_layers.2.weight"),
                                       read_f64(st, pfx + "in_layers.2.bias"), nullptr, t, t, h, w, c, c, 1, 1);
        const auto emb_w = read_f64(st, pfx + "emb_layers.1.weight"), emb_b = read_f64(st, pfx + "emb_layers.1.bias");
        const auto on_w = read_f64(st, pfx + "out_norm.weight"), on_b = read_f64(st, pfx + "out_norm.bias");
        std::vector<double> fw(static_cast<std::size_t>(c), 0.0), fb(static_cast<std::size_t>(c), 0.0);
        for (int i = 0; i < c; ++i) {
          double g = emb_b[std::size_t(i)], b_v = emb_b[std::size_t(c + i)];
          for (int j = 0; j < emb; ++j) {
            g += emb_w[std::size_t(i) * emb + j] * e_tilde[std::size_t(j)];
            b_v += emb_w[std::size_t(c + i) * emb + j] * e_tilde[std::size_t(j)];
          }
          fw[std::size_t(i)] = on_w[std::size_t(i)] * (1.0 + g);
          fb[std::size_t(i)] = on_b[std::size_t(i)] * (1.0 + g) + b_v;
        }
        auto h3_act = group_norm_clip_f64(h2_act, fw, fb, t * hw, c, k_groups, k_eps, true);
        x = conv3d_ndhwc_f64(h3_act, read_f64(st, pfx + "out_layers.2.weight"),
                             read_f64(st, pfx + "out_layers.2.bias"), &x, t, t, h, w, c, c, 1, 1);
      } else if (st.has(pfx + "dwconv.weight")) {
        auto hn = group_norm_clip_f64(x, read_f64(st, pfx + "norm.weight"), read_f64(st, pfx + "norm.bias"), t * hw, c,
                                      k_groups, k_eps, true);
        auto hd = temporal_dwconv_f64(hn, read_f64(st, pfx + "dwconv.weight"), read_f64(st, pfx + "dwconv.bias"), t, hw,
                                      c, kt);
        const auto pw_w = read_f64(st, pfx + "pwconv.weight"), pw_b = read_f64(st, pfx + "pwconv.bias");
        for (int p = 0; p < t * hw; ++p) {
          for (int co = 0; co < c; ++co) {
            double acc = pw_b[std::size_t(co)];
            for (int ci = 0; ci < c; ++ci) acc += hd[std::size_t(p) * c + ci] * pw_w[std::size_t(co) * c + ci];
            x[std::size_t(p) * c + co] += acc;
          }
        }
      } else {
        break;
      }
    }
  };

  run_stage("in_blocks", h1, w1);
  x = resize_bilinear_f64(x, t, h1, w1, h2, w2, c);
  if (has_sr) {
    x = spatial_residual_f64(x, read_f64(st, "spatial_residual.depthwise.weight"),
                             read_f64(st, "spatial_residual.depthwise.bias"),
                             read_f64(st, "spatial_residual.pointwise.weight"),
                             read_f64(st, "spatial_residual.pointwise.bias"), t, h2, w2, c);
  }
  run_stage("out_blocks", h2, w2);

  auto ho = group_norm_clip_f64(x, read_f64(st, "norm_out.weight"), read_f64(st, "norm_out.bias"), t * h2 * w2, c,
                                k_groups, k_eps, true);
  auto yo = conv3d_ndhwc_f64(ho, read_f64(st, "conv_out.weight"), read_f64(st, "conv_out.bias"), nullptr, t, t, h2, w2,
                             c, k_ci, 1, 1);

  const std::size_t thw2 = std::size_t(t) * h2 * w2;
  std::vector<double> z_out(std::size_t(k_ci) * thw2);
  for (int ti = 0; ti < t; ++ti)
    for (int yi = 0; yi < h2; ++yi)
      for (int xi = 0; xi < w2; ++xi)
        for (int ch = 0; ch < k_ci; ++ch) {
          const std::size_t pix = (std::size_t(ti) * h2 + yi) * w2 + xi;
          z_out[std::size_t(ch) * thw2 + pix] =
              yo[pix * k_ci + ch] * double(vae::k_default_latents_std[ch]) + double(vae::k_default_latents_mean[ch]);
        }
  return z_out;
}

}
