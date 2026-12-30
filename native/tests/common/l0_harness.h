#pragma once

#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::test {

inline bool require_gpu() noexcept {
  int count = 0;
  const cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    std::printf("SKIP: no CUDA GPU available (%s)\n", cudaGetErrorString(err));
    return false;
  }
  if (cudaSetDevice(0) != cudaSuccess) {
    (void)cudaGetLastError();
    std::printf("SKIP: cudaSetDevice(0) failed\n");
    return false;
  }
  return true;
}

template <class Fn>
inline int run_gpu(const char* name, Fn&& fn) {
  if (!require_gpu()) return k_skip_code;
  return run(name, std::forward<Fn>(fn));
}

}  // namespace tela::test

namespace tela::test::l0 {

using tela::test::require_gpu;
using tela::test::run_gpu;
using VramScope = ::test_gpu::VramScope;

inline constexpr std::size_t align_up(std::size_t value, std::size_t align) noexcept {
  return (value + align - 1u) & ~(align - 1u);
}

inline std::size_t sz(int a) noexcept { return static_cast<std::size_t>(a); }
inline std::size_t sz(int a, int b) noexcept { return sz(a) * sz(b); }
inline std::size_t sz(int a, int b, int c) noexcept { return sz(a) * sz(b) * sz(c); }

template <class T>
class DeviceArray {
 public:
  DeviceArray() noexcept = default;

  // Uninitialized by default so compute-sanitizer initcheck catches uninitialized reads.
  explicit DeviceArray(std::size_t n) : DeviceArray(uninit(n)) {}

  explicit DeviceArray(std::span<const T> src)
      : buf_(std::max<std::size_t>(src.size() * sizeof(T), 16)), count_(src.size()) {
    if (!src.empty()) {
      CUDA_CHECK(cudaMemcpy(buf_.ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
      tela::gpu::sync_setup(nullptr);
    }
  }

  explicit DeviceArray(const std::vector<T>& src) : DeviceArray(std::span<const T>(src)) {}

  static DeviceArray uninit(std::size_t n) {
    DeviceArray arr;
    arr.buf_ = ::test_gpu::DeviceBuf<std::uint8_t>(std::max<std::size_t>(n * sizeof(T), 16));
    arr.count_ = n;
    return arr;
  }

  static DeviceArray zeroed(std::size_t n) {
    DeviceArray arr = uninit(n);
    if (n > 0) {
      CUDA_CHECK(cudaMemset(arr.get(), 0, n * sizeof(T)));
      tela::gpu::sync_setup(nullptr);
    }
    return arr;
  }

  static DeviceArray guarded(std::size_t n, std::size_t guard_bytes = 4096, std::uint8_t canary = 0xA5) {
    const std::size_t aligned_guard = align_up(std::max<std::size_t>(guard_bytes, 256), 256);
    const std::size_t payload_bytes = std::max<std::size_t>(n * sizeof(T), 16);
    const std::size_t total_bytes = aligned_guard + payload_bytes + aligned_guard;
    DeviceArray arr;
    arr.buf_ = ::test_gpu::DeviceBuf<std::uint8_t>(total_bytes);
    arr.count_ = n;
    arr.guard_bytes_ = aligned_guard;
    arr.payload_alloc_bytes_ = payload_bytes;
    arr.guard_canary_ = canary;
    std::uint8_t* base = arr.buf_.ptr;
    CUDA_CHECK(cudaMemset(base, canary, aligned_guard));
    CUDA_CHECK(cudaMemset(base + aligned_guard + payload_bytes, canary, aligned_guard));
    tela::gpu::sync_setup(nullptr);
    return arr;
  }

  T* get() noexcept {
    if (!buf_.ptr) return nullptr;
    return reinterpret_cast<T*>(buf_.ptr + guard_bytes_);
  }

  const T* get() const noexcept {
    if (!buf_.ptr) return nullptr;
    return reinterpret_cast<const T*>(buf_.ptr + guard_bytes_);
  }

  std::size_t count() const noexcept { return count_; }
  std::size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool is_guarded() const noexcept { return guard_bytes_ > 0; }

  void check_guards(const char* label = "DeviceArray::guarded") const {
    if (guard_bytes_ == 0 || !buf_.ptr) return;
    const std::uint8_t* base = buf_.ptr;
    std::vector<std::uint8_t> front(guard_bytes_);
    std::vector<std::uint8_t> back(guard_bytes_);
    CUDA_CHECK(cudaMemcpy(front.data(), base, guard_bytes_, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(back.data(), base + guard_bytes_ + payload_alloc_bytes_, guard_bytes_,
                          cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < guard_bytes_; ++i) {
      if (front[i] != guard_canary_) {
        tela::test::fail_at(__FILE__, __LINE__,
                            std::string(label) + ": underflow OOB write at front guard -" +
                                std::to_string(guard_bytes_ - i) + "B");
      }
      if (back[i] != guard_canary_) {
        tela::test::fail_at(__FILE__, __LINE__,
                            std::string(label) + ": overflow OOB write at back guard +" +
                                std::to_string(i) + "B");
      }
    }
  }

  void zero(cudaStream_t stream = nullptr) {
    if (count_ > 0 && buf_.ptr) CUDA_CHECK(cudaMemsetAsync(get(), 0, count_ * sizeof(T), stream));
  }

  void poison(std::uint8_t byte = 0xFF, cudaStream_t stream = nullptr) {
    if (count_ > 0 && buf_.ptr) CUDA_CHECK(cudaMemsetAsync(get(), byte, count_ * sizeof(T), stream));
  }

  void poison_nan(cudaStream_t stream = nullptr) { poison(0xFF, stream); }

  void upload(std::span<const T> src) {
    TELA_TEST_EQ(src.size(), count_);
    if (count_ > 0) {
      CUDA_CHECK(cudaMemcpy(get(), src.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
      tela::gpu::sync_setup(nullptr);
    }
  }

  void upload(const std::vector<T>& src) { upload(std::span<const T>(src)); }

  std::vector<T> download() const {
    std::vector<T> out(count_);
    if (count_ > 0) {
      CUDA_CHECK(cudaMemcpy(out.data(), get(), count_ * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return out;
  }

 private:
  ::test_gpu::DeviceBuf<std::uint8_t> buf_;
  std::size_t count_ = 0;
  std::size_t guard_bytes_ = 0;
  std::size_t payload_alloc_bytes_ = 0;
  std::uint8_t guard_canary_ = 0xA5;
};

struct GpuContext {
  tela::gpu::Facts facts{};
  tela::gpu::Stream stream;

  GpuContext() : facts(tela::gpu::read(0)), stream(tela::gpu::Stream::create()) {}

  void sync() const { tela::gpu::sync_download(stream.get()); }
};

struct Rng {
  std::uint64_t state;
  bool has_spare = false;
  double spare = 0.0;

  explicit Rng(std::uint64_t seed = 1) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

  std::uint64_t next() noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  double uniform() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double uniform(double lo, double hi) noexcept { return lo + (hi - lo) * uniform(); }

  double normal() noexcept {
    if (has_spare) {
      has_spare = false;
      return spare;
    }
    double u1 = 0.0;
    do {
      u1 = uniform();
    } while (u1 <= 1e-30);
    const double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * 3.14159265358979323846 * u2;
    spare = r * std::sin(theta);
    has_spare = true;
    return r * std::cos(theta);
  }
};

inline double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

template <class T>
inline T softcap(T x, T cap) noexcept {
  return std::tanh(x / cap) * cap;
}

inline double to_f64(float v) noexcept { return static_cast<double>(v); }
inline double to_f64(double v) noexcept { return v; }
inline double to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(__bfloat162float(v)); }
inline double to_f64(__half v) noexcept { return static_cast<double>(__half2float(v)); }

inline std::vector<double> to_f64(std::span<const float> values) {
  std::vector<double> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i] = static_cast<double>(values[i]);
  return out;
}

inline std::vector<float> rand_uniform_vec(Rng& rng, std::size_t n, double lo, double hi) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(rng.uniform(lo, hi));
  return out;
}

inline std::vector<float> randn(Rng& rng, std::size_t n, double scale, double offset = 0.0) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(offset + rng.normal() * scale);
  return out;
}

inline std::vector<__nv_bfloat16> randn_bf16(Rng& rng, std::size_t n, double scale, double offset = 0.0) {
  std::vector<__nv_bfloat16> out(n);
  for (__nv_bfloat16& v : out) v = __float2bfloat16_rn(static_cast<float>(offset + rng.normal() * scale));
  return out;
}

template <class T>
inline double max_abs(const std::vector<T>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = to_f64(got[i]);
    TELA_TEST_CHECK(std::isfinite(g));
    worst = std::max(worst, std::fabs(g - ref[i]));
  }
  return worst;
}

template <class T>
inline double rel_l2(const std::vector<T>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = to_f64(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

template <class T>
inline double cosine(const std::vector<T>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double dot = 0.0;
  double ng = 0.0;
  double nr = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = to_f64(got[i]);
    const double r = ref[i];
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  return dot / std::sqrt(std::max(ng * nr, 1e-30));
}

inline double rms(const std::vector<double>& values) noexcept {
  double sum_sq = 0.0;
  for (double v : values) sum_sq += v * v;
  return std::sqrt(sum_sq / static_cast<double>(std::max<std::size_t>(1, values.size())));
}

template <class T>
inline double rms_ratio(const std::vector<T>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double got2 = 0.0;
  double ref2 = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = to_f64(got[i]);
    TELA_TEST_CHECK(std::isfinite(g));
    got2 += g * g;
    ref2 += ref[i] * ref[i];
  }
  if (ref2 > 1e-24) return std::sqrt(got2 / ref2);
  return got2 <= 1e-24 ? 1.0 : std::numeric_limits<double>::infinity();
}

struct OracleCheck {
  const char* what;
  double rel;
  double abs;
  double frac;

  bool operator()(const std::vector<float>& got, const std::vector<double>& ref,
                  const std::vector<double>* rounded = nullptr) const {
    TELA_TEST_EQ(got.size(), ref.size());
    if (rounded) TELA_TEST_EQ(rounded->size(), ref.size());
    double worst = 0.0;
    std::size_t bad = 0;
    std::size_t off = 0;
    std::size_t worst_idx = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
      const double tol = rel * std::fabs(ref[i]) + abs;
      if (!(diff <= tol)) ++bad;
      const double ratio = tol > 0.0 ? diff / tol : (diff > 0.0 ? 1e30 : 0.0);
      if (ratio > worst) {
        worst = ratio;
        worst_idx = i;
      }
      if (rounded && static_cast<double>(got[i]) != (*rounded)[i]) ++off;
    }
    const double off_frac = got.empty() ? 0.0 : static_cast<double>(off) / static_cast<double>(got.size());
    const bool ok = (bad == 0 && off_frac <= frac);
    std::printf("%s %s: n=%zu worst err/tol=%.3f at %zu (got %.6g ref %.6g) out-of-tol=%zu off-rnd=%.4f\n",
                ok ? "PASS" : "FAIL", what, got.size(), worst, worst_idx,
                got.empty() ? 0.0 : static_cast<double>(got[worst_idx]),
                got.empty() ? 0.0 : ref[worst_idx], bad, off_frac);
    return ok;
  }
};

struct Fnv64 {
  ::test_gpu::Fnv1a64 hash;

  template <class T>
  void add(const std::vector<T>& v) noexcept {
    hash.add(v);
  }

  template <class T>
  void add_val(const T& v) noexcept {
    hash.add(&v, sizeof(T));
  }

  std::uint64_t value() const noexcept { return hash.value; }
};

template <class Fn>
inline float event_elapsed_us(tela::gpu::Event& ev0, tela::gpu::Event& ev1, cudaStream_t stream, Fn&& fn) {
  ev0.record(stream);
  fn();
  ev1.record(stream);
  tela::gpu::sync_download(stream);
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
  return ms * 1000.0f;
}

template <class T, class CaptureFn, class PoisonFn>
inline void verify_graph_capture_parity(cudaStream_t stream, CaptureFn&& fn, DeviceArray<T>& out,
                                        PoisonFn&& poison_scratch) {
  TELA_TEST_CHECK(stream != nullptr);

  out.poison_nan(stream);
  poison_scratch();
  fn();
  tela::gpu::sync_download(stream);
  if (out.is_guarded()) out.check_guards("verify_graph_capture_parity(eager)");
  const std::vector<T> eager_ref = out.download();

  if constexpr (std::is_floating_point_v<T> || std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
    for (std::size_t i = 0; i < eager_ref.size(); ++i) {
      TELA_TEST_CHECK(std::isfinite(to_f64(eager_ref[i])));
    }
  }
  if (!eager_ref.empty()) {
    const auto raw_bytes = std::as_bytes(std::span<const T>(eager_ref));
    TELA_TEST_CHECK(
        std::any_of(raw_bytes.begin(), raw_bytes.end(), [](std::byte b) { return b != std::byte{0xFF}; }));
  }

  ::test_gpu::detail::GraphHandle graph;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  {
    ::test_gpu::detail::GraphCaptureGuard cap_guard(stream);
    fn();
    cap_guard.disarm();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph.graph));
  }
  TELA_TEST_CHECK(graph.graph != nullptr);

  ::test_gpu::detail::GraphExecHandle exec;
  CUDA_CHECK(cudaGraphInstantiate(&exec.exec, graph.graph, 0));

  for (int replay = 0; replay < 2; ++replay) {
    out.poison_nan(stream);
    poison_scratch();
    CUDA_CHECK(cudaGraphLaunch(exec.exec, stream));
    tela::gpu::sync_download(stream);
    if (out.is_guarded()) out.check_guards("verify_graph_capture_parity(replay)");
    const std::vector<T> graph_out = out.download();
    TELA_TEST_EQ(graph_out.size(), eager_ref.size());
    TELA_TEST_CHECK(graph_out.empty() ||
                    std::memcmp(graph_out.data(), eager_ref.data(), graph_out.size() * sizeof(T)) == 0);
  }
}

template <class T, class CaptureFn, class PoisonFn>
inline void verify_graph_capture_parity(cudaStream_t stream, CaptureFn&& fn, ::test_gpu::DeviceBuf<T>& out,
                                        PoisonFn&& poison_scratch) {
  ::test_gpu::verify_graph_capture_parity(stream, std::forward<CaptureFn>(fn), out,
                                          std::forward<PoisonFn>(poison_scratch));
}

}  // namespace tela::test::l0
