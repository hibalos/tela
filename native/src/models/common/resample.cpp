#include "models/common/resample.h"

#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace tela::media {

namespace {

constexpr std::size_t k_max_polyphase_table_bytes = std::size_t(16) << 20;
constexpr std::size_t k_max_resampled_bytes = std::size_t(512) << 20;
constexpr double k_max_rate_ratio = 1024.0;

}  // namespace

ResampledAudio resample_polyphase(const float* pcm, int count, int in_channels, int in_rate, int out_channels,
                                  int out_rate) {
  if (!pcm || count <= 0 || in_channels < 1 || out_channels < 1 || in_rate <= 0 || out_rate <= 0)
    throw std::invalid_argument("resample_polyphase: invalid audio parameters");

  const double ratio = double(out_rate) / double(in_rate);
  if (ratio > k_max_rate_ratio || (1.0 / ratio) > k_max_rate_ratio)
    throw std::invalid_argument("resample_polyphase: sample rate ratio exceeds supported bound");

  const std::int64_t gcd = std::gcd(std::int64_t(in_rate), std::int64_t(out_rate));
  const std::int64_t orig = std::int64_t(in_rate) / gcd;
  const std::int64_t neu = std::int64_t(out_rate) / gcd;
  const std::int64_t out_count_64 = div_up(neu * std::int64_t(count), orig);
  if (out_count_64 <= 0 || out_count_64 > std::numeric_limits<int>::max())
    throw std::invalid_argument("resample_polyphase: output sample count overflow");
  const std::size_t total_out_samples = std::size_t(out_channels) * std::size_t(out_count_64);
  if (total_out_samples / std::size_t(out_channels) != std::size_t(out_count_64) ||
      total_out_samples > k_max_resampled_bytes / sizeof(float)) {
    throw std::invalid_argument("resample_polyphase: output buffer exceeds memory limit");
  }

  constexpr double k_lowpass_width = 6.0;
  constexpr double k_rolloff = 0.99;
  constexpr double k_pi = std::numbers::pi_v<double>;
  const double base_d = double(std::min(orig, neu)) * k_rolloff;
  const std::int64_t width_64 =
      static_cast<std::int64_t>(std::ceil(k_lowpass_width * double(orig) / base_d));
  const std::int64_t taps_64 = 2 * width_64 + orig;

  ResampledAudio out;
  out.count = static_cast<int>(out_count_64);
  out.channels = out_channels;
  out.rate = out_rate;
  out.samples.resize(total_out_samples);

  const bool use_table =
      taps_64 > 0 && taps_64 <= std::numeric_limits<int>::max() && neu <= std::numeric_limits<int>::max() &&
      std::uint64_t(neu) <= (k_max_polyphase_table_bytes / sizeof(float)) / std::uint64_t(taps_64);

  if (use_table) {
    const int orig_i = static_cast<int>(orig);
    const int neu_i = static_cast<int>(neu);
    const int width = static_cast<int>(width_64);
    const int taps = static_cast<int>(taps_64);
    const float base = float(base_d);
    constexpr float k_pi_f = std::numbers::pi_v<float>;
    constexpr float k_lp_f = float(k_lowpass_width);

    const double half_support = k_lowpass_width * double(orig_i) / base_d;
    std::vector<int> phase_lo(static_cast<std::size_t>(neu_i), 0);
    std::vector<int> phase_hi(static_cast<std::size_t>(neu_i), 0);
    std::vector<float> rows(std::size_t(neu_i) * std::size_t(taps), 0.f);
    for (int phase = 0; phase < neu_i; ++phase) {
      const double center = double(phase) * double(orig_i) / double(neu_i) + double(width);
      const int j_lo = std::max(0, static_cast<int>(std::floor(center - half_support)));
      const int j_hi = std::min(taps, static_cast<int>(std::ceil(center + half_support)) + 1);
      phase_lo[std::size_t(phase)] = j_lo;
      phase_hi[std::size_t(phase)] = j_hi;
      float* row = &rows[std::size_t(phase) * std::size_t(taps)];
      for (int j = j_lo; j < j_hi; ++j) {
        float t = float(-phase) / float(neu_i) + float(j - width) / float(orig_i);
        t = std::clamp(t * base, -k_lp_f, k_lp_f);
        const float window = std::pow(std::cos(t * k_pi_f / k_lp_f / 2.f), 2.f);
        t *= k_pi_f;
        const float sinc = t == 0.f ? 1.f : std::sin(t) / t;
        row[static_cast<std::size_t>(j)] = sinc * (window * (base / float(orig_i)));
      }
    }

    for (int s = 0; s < out_channels; ++s) {
      const int source = std::min(s, in_channels - 1);
      for (int o = 0; o < out.count; ++o) {
        const int group = o / neu_i;
        const int phase = o % neu_i;
        const float* row = &rows[std::size_t(phase) * std::size_t(taps)];
        const std::int64_t base_at = std::int64_t(group) * orig_i - width;
        const std::int64_t j_lo = std::max<std::int64_t>(phase_lo[std::size_t(phase)], -base_at);
        const std::int64_t j_hi = std::min<std::int64_t>(phase_hi[std::size_t(phase)], std::int64_t(count) - base_at);
        double sum = 0.0;
        for (std::int64_t j = j_lo; j < j_hi; ++j) {
          const float weight = row[static_cast<std::size_t>(j)];
          if (weight != 0.f) sum += double(weight) * pcm[(base_at + j) * in_channels + source];
        }
        out.samples[std::size_t(s) * std::size_t(out.count) + std::size_t(o)] = float(sum);
      }
    }
    return out;
  }

  const double scale = std::min(1.0, ratio) * k_rolloff;
  const std::int64_t half_support = static_cast<std::int64_t>(std::ceil(k_lowpass_width / scale)) + 1;
  const double step = double(in_rate) / double(out_rate);
  for (int o = 0; o < out.count; ++o) {
    const double center = double(o) * step;
    const std::int64_t lo = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::floor(center)) - half_support);
    const std::int64_t hi = std::min<std::int64_t>(std::int64_t(count) - 1,
                                                    static_cast<std::int64_t>(std::ceil(center)) + half_support);
    for (int s = 0; s < out_channels; ++s) {
      const int source = std::min(s, in_channels - 1);
      double sum = 0.0;
      for (std::int64_t at = lo; at <= hi; ++at) {
        const double t = (double(at) - center) * scale;
        if (std::abs(t) >= k_lowpass_width) continue;
        const double c = std::cos(t * k_pi / (2.0 * k_lowpass_width));
        const double window = c * c;
        const double tp = t * k_pi;
        const double sinc = (tp == 0.0) ? 1.0 : (std::sin(tp) / tp);
        sum += sinc * window * scale * double(pcm[at * in_channels + source]);
      }
      out.samples[std::size_t(s) * std::size_t(out.count) + std::size_t(o)] = float(sum);
    }
  }
  return out;
}

}
