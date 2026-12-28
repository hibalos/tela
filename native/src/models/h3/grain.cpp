#include "models/h3/grain.h"

#include "core/os.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace tela::models::h3 {
namespace {

constexpr int k_max_workers = 8;

template<class Fn>
void parallel_rows(int rows, int workers, Fn fn) {
  const auto run = [&](int i) {
    const int begin = int(std::int64_t(rows) * i / workers);
    const int end = int(std::int64_t(rows) * (i + 1) / workers);
    for (int y = begin; y < end; ++y) fn(y);
  };
  std::array<std::jthread, k_max_workers - 1> pool;
  for (int i = 1; i < workers; ++i) pool[i - 1] = std::jthread(run, i);
  run(0);
}

float decay(float x) {
  // Relative error < 2e-6.
  constexpr int k_scale = 256, k_end = 24 * k_scale;
  static const auto table = [] {
    std::array<float, k_end + 1> values{};
    for (int i = 0; i <= k_end; ++i) values[i] = std::exp(-float(i) / k_scale);
    return values;
  }();
  const float at = x * k_scale;
  if (at >= k_end) return 0.f;
  const int i = int(at);
  return table[i] + (at - i) * (table[i + 1] - table[i]);
}

}

std::size_t GrainSink::workspace_bytes(int width, int height) {
  return os::checked_rgb_bytes(6 + 12 * int(sizeof(float)), height, width);
}

void GrainSink::open(int width, int height, int frames, double fps, const engine::VideoAudioSource& audio,
                     int num, int den) {
  width_ = width;
  height_ = height;
  seen_ = sent_ = 0;
  const auto n = os::checked_rgb_bytes(1, height, width);
  const int cores = os::probe_cpu_topology().usable_physical_cores;
  workers_ = std::clamp(std::min(cores, height / 32), 1, k_max_workers);
  for (Frame& f : frames_) {
    f.rgb.resize(n);
    f.high.resize(n);
    f.guide.resize(n);
  }
  tmp_.resize(n);
  low_.resize(n);
  out_.resize(n);
  sink_.open(width, height, frames, fps, audio, num, den);
}

void GrainSink::blur(const float* src, float* dst, int radius) {
  const auto stride = std::size_t(width_) * 3;
  const float inv = 1.f / float((2 * radius + 1) * (2 * radius + 1));
  parallel_rows(height_, workers_, [&](int y) {
    const auto start = std::size_t(y) * stride;
    auto* row = tmp_.data() + start;
    const auto* in = src + start;
    std::fill_n(row, stride, 0.f);
    for (int d = -radius; d <= radius; ++d) {
      const int lo = std::clamp(-d, 0, width_), hi = std::clamp(width_ - d, 0, width_);
      for (int x = 0; x < lo; ++x)
        for (int c = 0; c < 3; ++c) row[x * 3 + c] += in[c];
      for (int j = lo * 3; j < hi * 3; ++j) row[j] += in[j + 3 * d];
      for (int x = hi; x < width_; ++x)
        for (int c = 0; c < 3; ++c) row[x * 3 + c] += in[stride - 3 + c];
    }
  });
  parallel_rows(height_, workers_, [&](int y) {
    auto* row = dst + std::size_t(y) * stride;
    std::fill_n(row, stride, 0.f);
    for (int d = -radius; d <= radius; ++d) {
      const auto* in = tmp_.data() + std::size_t(std::clamp(y + d, 0, height_ - 1)) * stride;
      for (std::size_t i = 0; i < stride; ++i) row[i] += in[i];
    }
    for (std::size_t i = 0; i < stride; ++i) row[i] *= inv;
  });
}

void GrainSink::write_frame(const std::uint8_t* rgb) {
  Frame& f = frames_[seen_ % frames_.size()];
  std::copy_n(rgb, out_.size(), f.rgb.data());
  for (std::size_t i = 0; i < out_.size(); ++i) f.high[i] = rgb[i] / 255.f;
  blur(f.high.data(), low_.data(), 1);
  blur(low_.data(), low_.data(), 1);
  blur(low_.data(), f.guide.data(), 2);
  for (std::size_t i = 0; i < out_.size(); ++i) f.high[i] -= low_[i];
  if (++seen_ >= 3) emit(sent_++);
}

void GrainSink::emit(int index) {
  const auto& center = frames_[index % frames_.size()];
  if (seen_ < 3) return sink_.write_frame(center.rgb.data());
  constexpr float limit = 0.026f;
  constexpr float motion = -0.5f / (0.025f * 0.025f * 3.f), detail = -0.5f / (4.f * limit * limit);
  const auto neighbor = [&](int d) { return &frames_[std::clamp(index + d, 0, seen_ - 1) % frames_.size()]; };
  const Frame* neighbors[] = {neighbor(-2), neighbor(-1), neighbor(1), neighbor(2)};
  const auto filter = [&](std::size_t i, bool exact) {
    float sum[] = {center.high[i], center.high[i + 1], center.high[i + 2]};
    float weight = 1.f;
    for (int j = 0; j < 4; ++j) {
      const auto& other = *neighbors[j];
      float dist = 0.f, error = 0.f;
      for (int c = 0; c < 3; ++c) {
        const float diff = other.guide[i + c] - center.guide[i + c];
        dist += diff * diff;
        error = std::max(error, std::abs(other.high[i + c] - center.high[i + c]));
      }
      const float exponent = motion * dist + detail * error * error;
      const float w = (j == 1 || j == 2 ? 1.f : 0.7f) * (exact ? std::exp(exponent) : decay(-exponent));
      weight += w;
      for (int c = 0; c < 3; ++c) sum[c] += w * other.high[i + c];
    }
    bool near_tie = false;
    for (int c = 0; c < 3; ++c) {
      const float change = std::clamp(sum[c] / weight - center.high[i + c], -limit, limit);
      const float rgb = std::clamp(center.rgb[i + c] + 255.f * strength_ * change, 0.f, 255.f);
      const float rounded = std::nearbyint(rgb);
      near_tie |= std::abs(rounded - rgb) > 0.498f;
      out_[i + c] = std::uint8_t(rounded);
    }
    return near_tie;
  };
  parallel_rows(height_, workers_, [&](int y) {
    const auto begin = std::size_t(y) * width_ * 3;
    const auto end = begin + std::size_t(width_) * 3;
    // Exact exp near ties.
    for (auto i = begin; i < end; i += 3)
      if (filter(i, false)) filter(i, true);
  });
  sink_.write_frame(out_.data());
}

void GrainSink::finish() {
  while (sent_ < seen_) emit(sent_++);
  sink_.finish();
}

}
