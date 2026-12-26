#include "common/gpu_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/conv/conv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

using namespace tela;
using check::require;
using conv::Format;
using conv::Pad;
using conv::Shape;

constexpr conv::Path path = conv::Path::base;
constexpr int groups = 32;
constexpr float eps = 1e-6f;
constexpr double floor_margin = 1.02;     // FP32 arithmetic flips a few FP16 roundings; the rest is the floor
constexpr double stats_bar = 1e-5;        // mean in units of the group's std, rstd relative: a few FP32 ulps of the data
constexpr double scale_bar = 1e-6;        // the int8 scale relative to the oracle's
constexpr double tie_band = 1e-3;         // a code may differ by one where value / scale is this near a half
constexpr double dram_bar = 0.70;
constexpr std::uint64_t locked_hash = 0x9f223f4d2e3ee599ull;  // the outputs of the build that cleared this file's checks, written down on purpose

std::uint64_t hash = 14695981039346656037ull;

void lock(const void* bytes, std::size_t count) {
  const std::uint64_t* words = static_cast<const std::uint64_t*>(bytes);
  for (std::size_t i = 0; i < count / 8; ++i) hash = (hash ^ words[i]) * 1099511628211ull;
  for (std::size_t i = count / 8 * 8; i < count; ++i) hash = (hash ^ static_cast<const unsigned char*>(bytes)[i]) * 1099511628211ull;
}

void parallel_for(int n, const std::function<void(int)>& body) {
  const int threads = std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
  std::vector<std::jthread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (int i = t; i < n; i += threads) body(i);
    });
}

std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

double unit(std::uint64_t seed, std::uint64_t index) {
  return double(mix(seed + (index + 1) * 0x9E3779B97F4A7C15ull) >> 40) * (2.0 / 16777216.0) - 1.0;
}

struct Case {
  const char* name;
  Shape x;
  bool is_norm;
  Pad pad;
  std::uint64_t seed;
  bool is_speed = false;
  std::size_t values() const { return std::size_t(x.n) * x.d * x.h * x.w * x.c; }
};

int channels_of(const Case& c, Format format) { return c.x.c == 3 ? (format == Format::fp16 ? 8 : 16) : c.x.c; }

int reflect(int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; }

struct Oracle {
  Case c;
  std::vector<__half> x, gamma, beta;
  std::vector<double> mean, rstd, peak;  // [frames, groups] x2, [n]

  std::size_t rows() const { return std::size_t(c.x.h) * c.x.w; }
  int frames() const { return c.x.n * c.x.d; }

  explicit Oracle(const Case& cs) : c(cs) {
    const int channels = c.x.c;
    x.resize(c.values()), gamma.resize(channels), beta.resize(channels);
    for (int ch = 0; ch < channels; ++ch) {
      gamma[ch] = __float2half_rn(float(1.0 + 0.7 * unit(c.seed + 1, ch)));
      beta[ch] = __float2half_rn(float(0.5 * unit(c.seed + 2, ch)));
    }
    parallel_for(frames(), [&](int f) {
      const double gain = 1.0 + 0.3 * ((f * 7) % 5);
      for (std::size_t r = 0; r < rows(); ++r)
        for (int ch = 0; ch < channels; ++ch) {
          const std::size_t i = (std::size_t(f) * rows() + r) * channels + ch;
          const double offset = 20.0 * unit(c.seed + 3, ch) * (ch % 31 == 0 ? 10.0 : 1.0), spread = 0.1 + 1.5 * (unit(c.seed + 4, ch) + 1.0);
          double v = offset + spread * gain * (unit(c.seed, 3 * i) + unit(c.seed, 3 * i + 1) + unit(c.seed, 3 * i + 2));
          if (mix(c.seed + 5 + i) % 4096 == 0) v = offset + (v - offset) * (1 + f) * 12.0;
          x[i] = __float2half_rn(float(std::clamp(v, -60000.0, 60000.0)));
        }
    });
    if (c.is_norm) {
      mean.resize(std::size_t(frames()) * groups), rstd.resize(mean.size());
      const int per_group = channels / groups;
      parallel_for(frames() * groups, [&](int fg) {
        const int f = fg / groups, g = fg % groups;
        double sum = 0, squares = 0;
        for (std::size_t r = 0; r < rows(); ++r)
          for (int k = 0; k < per_group; ++k) sum += double(__half2float(x[(std::size_t(f) * rows() + r) * channels + g * per_group + k]));
        const double m = sum / (double(rows()) * per_group);
        for (std::size_t r = 0; r < rows(); ++r)
          for (int k = 0; k < per_group; ++k) {
            const double d = double(__half2float(x[(std::size_t(f) * rows() + r) * channels + g * per_group + k])) - m;
            squares += d * d;
          }
        mean[fg] = m, rstd[fg] = 1.0 / std::sqrt(squares / (double(rows()) * per_group) + double(eps));
      });
    }
    std::vector<double> frame_peak(frames(), 0.0);
    parallel_for(frames(), [&](int f) {
      for (int y = 0; y < c.x.h; ++y)
        for (int xx = 0; xx < c.x.w; ++xx)
          for (int ch = 0; ch < channels; ++ch) frame_peak[f] = std::max(frame_peak[f], std::fabs(value(f, y, xx, ch)));
    });
    peak.assign(c.x.n, 0.0);
    for (int f = 0; f < frames(); ++f) peak[f / c.x.d] = std::max(peak[f / c.x.d], frame_peak[f]);
  }

  double value(int f, int y, int xx, int ch) const {
    const double v = double(__half2float(x[((std::size_t(f) * c.x.h + y) * c.x.w + xx) * c.x.c + ch]));
    if (!c.is_norm) return v;
    const int g = ch / (c.x.c / groups);
    const double z = (v - mean[std::size_t(f) * groups + g]) * rstd[std::size_t(f) * groups + g] * double(__half2float(gamma[ch])) +
                     double(__half2float(beta[ch]));
    return z / (1.0 + std::exp(-z));
  }
};

std::vector<std::pair<std::string, double>> reference_errors() {
  const std::filesystem::path root = check::data_root();
  const std::filesystem::path file = root.empty() ? std::filesystem::path{} : (root / "refs/R3-VAE/prepare-reference-errors.json");
  std::vector<std::pair<std::string, double>> out;
  if (!std::filesystem::exists(file)) return out;
  std::ifstream in(file);
  const nlohmann::json parsed = nlohmann::json::parse(in);
  for (const auto& [name, entry] : parsed.items()) out.emplace_back(name, entry.at("kitchen_rel_l2").get<double>());
  return out;
}

struct Sums {
  double ours = 0, floor = 0, norm = 0, worst_tie = 0;
  long long bad_pad = 0, flips = 0, bad_codes = 0;
};

template <class Code>
Sums compare_frame(const Oracle& o, const Case& c, int channels, int fo, const Code* out, double scale) {
  const int frames_out = c.x.d + c.pad.front, item = fo / frames_out, t = fo % frames_out - c.pad.front;
  const int h_out = c.x.h + c.pad.top + c.pad.bottom, w_out = c.x.w + c.pad.left + c.pad.right;
  Sums s;
  const auto at = [&](int frame, int y, int xx, int ch) { return ((std::size_t(frame) * h_out + y) * w_out + xx) * channels + ch; };
  for (int y = 0; y < h_out; ++y)
    for (int xx = 0; xx < w_out; ++xx)
      for (int ch = 0; ch < channels; ++ch) {
        const int ys = reflect(y - c.pad.top, c.x.h), xs = reflect(xx - c.pad.left, c.x.w);
        const bool is_pad = t < 0 || ch >= c.x.c || y < c.pad.top || y >= c.pad.top + c.x.h || xx < c.pad.left || xx >= c.pad.left + c.x.w;
        const double want = t < 0 || ch >= c.x.c ? 0.0 : o.value(item * c.x.d + t, ys, xs, ch);
        const Code got = out[at(fo, y, xx, ch)];
        if (is_pad) {
          const Code copy = t < 0 || ch >= c.x.c ? Code{} : out[at(fo, ys + c.pad.top, xs + c.pad.left, ch)];
          if (std::memcmp(&got, &copy, sizeof(Code)) != 0) ++s.bad_pad;
        }
        if constexpr (std::is_same_v<Code, __half>) {
          const double rounded = double(__half2float(__float2half_rn(float(want))));
          s.ours += (double(__half2float(got)) - want) * (double(__half2float(got)) - want);
          s.floor += (rounded - want) * (rounded - want);
          s.norm += want * want;
        } else {
          const double q = scale > 0 ? want / scale : 0.0, expected = std::clamp(std::nearbyint(q), -127.0, 127.0), tie = std::fabs(q - std::floor(q) - 0.5);
          if (double(got) != expected) {
            if (std::fabs(double(got) - expected) == 1.0 && tie <= tie_band) ++s.flips, s.worst_tie = std::max(s.worst_tie, tie_band - tie);
            else ++s.bad_codes;
          }
        }
      }
  return s;
}

struct ConvBuffers {
  test_gpu::DeviceBuf<__half> x, gamma, beta;
  test_gpu::DeviceBuf<float> stats;
  test_gpu::DeviceBuf<std::byte> prepared;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void check_speed(const Case& c, Format format, const ConvBuffers& d, std::size_t prepared_bytes) {
  constexpr int runs = 7;
  const int channels = channels_of(c, format);
  const Pad pad = c.pad;
  const Shape shape = c.x;
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin)), CUDA_CHECK(cudaEventCreate(&end));
  std::vector<double> ms;
  for (int i = 0; i < runs + 1; ++i) {
    CUDA_CHECK(cudaEventRecord(begin, nullptr));
    conv::stats(path, d.x.ptr, shape, groups, eps, d.stats.ptr, nullptr);
    conv::prepare(path, format, d.x.ptr, shape, d.stats.ptr, d.gamma.ptr, d.beta.ptr, groups, pad, channels, d.prepared.ptr, nullptr);
    CUDA_CHECK(cudaEventRecord(end, nullptr));
    CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    if (i > 0) ms.push_back(elapsed);
  }
  CUDA_CHECK(cudaEventDestroy(begin)), CUDA_CHECK(cudaEventDestroy(end));
  int clock_khz = 0, bus_bits = 0, sm_khz = 0, integrated = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_khz, cudaDevAttrClockRate, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
  const double peak = gpu::dram_peak_gbps(clock_khz, bus_bits, integrated != 0);
  const double x_bytes = double(c.values()) * sizeof(__half), passes = format == Format::int8 ? 3 : 2;
  const double gbps = (passes * x_bytes + double(prepared_bytes)) / (median(ms) * 1e-3) / 1e9;
  std::printf("  speed %-10s %s: %.3f ms (min %.3f, max %.3f of %d), %.0f GB/s = %.1f %% of %.0f GB/s DRAM peak (SM clock cap %d MHz)\n", c.name,
              format == Format::fp16 ? "fp16" : "int8", median(ms), *std::min_element(ms.begin(), ms.end()),
              *std::max_element(ms.begin(), ms.end()), runs, gbps, 100 * gbps / peak, peak, sm_khz / 1000);
  require(gbps >= dram_bar * peak, std::string("speed ") + c.name + ": under the DRAM bar");
}

void run_case(const Case& c, bool is_small, bool bench, const std::vector<std::pair<std::string, double>>& references) {
  const Oracle o(c);
  ConvBuffers d{test_gpu::DeviceBuf<__half>(o.x), test_gpu::DeviceBuf<__half>(o.gamma), test_gpu::DeviceBuf<__half>(o.beta), {}, {}};
  const std::size_t frames = std::size_t(c.x.n) * c.x.d;

  if (c.is_norm) {
    d.stats = test_gpu::DeviceBuf<float>(conv::stats_bytes(c.x, groups) / sizeof(float));
    d.stats.fill_byte(0xFF);
    conv::stats(path, d.x.ptr, c.x, groups, eps, d.stats.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got = d.stats.download(frames * groups * 2);
    double worst_mean = 0, worst_rstd = 0;
    for (std::size_t i = 0; i < frames * groups; ++i) {
      worst_mean = std::max(worst_mean, std::fabs(double(got[2 * i]) - o.mean[i]) * o.rstd[i]);
      worst_rstd = std::max(worst_rstd, std::fabs(double(got[2 * i + 1]) - o.rstd[i]) / o.rstd[i]);
    }
    test_gpu::DeviceBuf<float> again(conv::stats_bytes(c.x, groups) / sizeof(float));
    again.fill_byte(0xFF);
    conv::stats(path, d.x.ptr, c.x, groups, eps, again.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got_again = again.download(frames * groups * 2);
    std::printf("  %-10s stats: worst mean error %.2e std, worst rstd error %.2e (bar %.0e)%s\n", c.name, worst_mean,
                worst_rstd, stats_bar, got == got_again ? ", two launches byte-identical" : ", TWO LAUNCHES DIFFER");
    require(worst_mean <= stats_bar && worst_rstd <= stats_bar, std::string(c.name) + ": statistics off the oracle");
    require(std::memcmp(got.data(), got_again.data(), got.size() * sizeof(float)) == 0,
            std::string(c.name) + ": statistics changed between two launches of the same work");
    lock(got.data(), got.size() * sizeof(float));
  }

  for (Format format : {Format::fp16, Format::int8}) {
    const int channels = channels_of(c, format);
    const std::size_t bytes = conv::prepared_bytes(format, c.x, c.pad, channels);
    d.prepared = test_gpu::DeviceBuf<std::byte>(bytes);
    d.prepared.fill_byte(0x7F);
    const conv::Input in = conv::prepare(path, format, d.x.ptr, c.x, d.stats.ptr, c.is_norm ? d.gamma.ptr : nullptr,
                                         c.is_norm ? d.beta.ptr : nullptr, groups, c.pad, channels, d.prepared.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Shape s = in.shape;
    require(s.n == c.x.n && s.d == c.x.d + c.pad.front && s.h == c.x.h + c.pad.top + c.pad.bottom && s.w == c.x.w + c.pad.left + c.pad.right &&
                s.c == channels,
            "prepare returned the wrong shape");
    const std::size_t count = std::size_t(s.n) * s.d * s.h * s.w * s.c;
    const int frames_out = s.n * s.d;
    std::vector<Sums> sums(frames_out);
    const std::string label = std::string(c.name) + (format == Format::fp16 ? " fp16" : " int8");
    if (format == Format::fp16) {
      const std::vector<__half> got = test_gpu::download_vec<__half>(in.codes, count);
      parallel_for(frames_out, [&](int fo) { sums[fo] = compare_frame<__half>(o, c, channels, fo, got.data(), 0.0); });
      lock(got.data(), count * sizeof(__half));
    } else {
      const std::vector<float> scale = test_gpu::download_vec<float>(in.scale, c.x.n);
      const std::vector<std::int8_t> got = test_gpu::download_vec<std::int8_t>(in.codes, count);
      double worst_scale = 0;
      for (int n = 0; n < c.x.n; ++n) worst_scale = std::max(worst_scale, std::fabs(double(scale[n]) - o.peak[n] / 127.0) / (o.peak[n] / 127.0));
      std::printf("  %-18s scale: worst error %.2e of the oracle's (bar %.0e)\n", label.c_str(), worst_scale, scale_bar);
      require(worst_scale <= scale_bar, label + ": the int8 scale is not the item's largest magnitude / 127");
      parallel_for(frames_out, [&](int fo) {
        sums[fo] = compare_frame<std::int8_t>(o, c, channels, fo, got.data(), o.peak[fo / s.d] / 127.0);
      });
      lock(got.data(), count);
      lock(scale.data(), scale.size() * sizeof(float));
    }
    Sums total;
    for (const Sums& f : sums) {
      total.ours += f.ours, total.floor += f.floor, total.norm += f.norm, total.worst_tie = std::max(total.worst_tie, f.worst_tie);
      total.bad_pad += f.bad_pad, total.flips += f.flips, total.bad_codes += f.bad_codes;
    }
    require(total.bad_pad == 0, label + ": padded positions are not exact (" + std::to_string(total.bad_pad) + " wrong)");
    if (format == Format::fp16) {
      const double mine = std::sqrt(total.ours / total.norm), floor = std::sqrt(total.floor / total.norm);
      double bar = floor_margin * floor;
      for (const auto& [name, error] : references)
        if (name == c.name) bar = std::max(bar, error);
      std::printf("  %-18s rel L2 %.3e  rounding floor %.3e  ratio %.4f  bar %.3e\n", label.c_str(), mine, floor, mine / floor, bar);
      require(mine <= bar, label + ": over the bar");
    } else {
      std::printf("  %-18s codes: %lld wrong, %lld one-off on ties (of %zu), padding exact\n", label.c_str(), total.bad_codes, total.flips, count);
      require(total.bad_codes == 0, label + ": codes are not round(value / scale)");
    }
    if (c.is_speed && bench && !is_small) check_speed(c, format, d, bytes);
  }
}

}  // namespace

int main(int argc, char** argv) {
  return test_gpu::run("kernels_conv_prepare", [&] {
    bool is_small = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "small") is_small = true;
      if (std::string(argv[i]) == "--bench") bench = true;
    }

    constexpr Pad same{2, 1, 1, 1, 1}, down{2, 0, 1, 0, 1}, sheet{0, 1, 1, 1, 1};
    const std::vector<Case> cases = {
        {"tile", {2, 3, 20, 18, 64}, true, same, 11},
        {"frame", {2, 1, 12, 12, 128}, true, sheet, 12},
        {"down-tail", {1, 4, 17, 13, 32}, false, down, 13},
        {"conv_in", {1, 3, 16, 16, 3}, false, same, 14},
        {"tail-1024", {1, 3, 9, 13, 1024}, true, same, 15},
        {"level-5", {2, 5, 16, 16, 1024}, true, same, 16},
        {"level-3", {2, 5, 32, 32, 512}, true, same, 17},
        {"level-2", {2, 9, 64, 64, 256}, true, same, 18},
        {"level-1", {2, 17, 128, 128, 256}, true, same, 19},
        {"down-1", {1, 17, 128, 128, 256}, false, down, 20},
        {"sheet", {2, 1, 256, 256, 128}, true, sheet, 21},
        {"conv_in-256", {1, 17, 256, 256, 3}, false, same, 22},
        {"level-0", {1, 17, 256, 256, 128}, true, same, 23, true},
    };

    const __half dummy{};
    float out[4];
    require(!check::error_of([&] { conv::stats(path, &dummy, {1, 1, 4, 4, 96}, groups, eps, out, nullptr); }).empty(),
            "a row of 12 vectors must throw");
    require(!check::error_of([&] { conv::prepare(path, Format::fp16, &dummy, {1, 1, 1, 8, 8}, nullptr, nullptr, nullptr, groups, sheet, 8, nullptr, nullptr); })
                 .empty(),
            "reflect padding of a one-row frame must throw");

    const auto references = reference_errors();
    std::printf("reference errors: %s\n", references.empty() ? "none yet (rounding floor only)" : "read");
    for (const Case& c : cases)
      if (!is_small || c.values() <= 4'000'000) run_case(c, is_small, bench, references);
    if (is_small) return;
    std::printf("output hash %016llx (locked %016llx)\n", static_cast<unsigned long long>(hash), static_cast<unsigned long long>(locked_hash));
    require(hash == locked_hash, "outputs changed from the locked build: if on purpose, write the new hash into locked_hash");
  });
}
