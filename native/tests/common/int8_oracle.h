#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "core/check.h"

namespace oracle {

class Random {
 public:
  explicit Random(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  double uniform() { return double(next() >> 11) * 0x1.0p-53; }
  double gaussian() {  // the sum of 12 uniforms: mean 0, variance 1
    double sum = -6;
    for (int i = 0; i < 12; ++i) sum += uniform();
    return sum;
  }

 private:
  std::uint64_t state_;
};

template <class T>
struct Buffer {
  T* pointer = nullptr;
  std::size_t count = 0;
  explicit Buffer(std::size_t n) : count(n) { CUDA_CHECK(cudaMalloc(&pointer, n * sizeof(T))); }
  explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
    CUDA_CHECK(cudaMemcpy(pointer, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Buffer() { cudaFree(pointer); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  std::vector<T> download() const {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
};

constexpr int group = 256;

inline const std::vector<double>& hadamard() {
  static std::vector<double> h;
  if (h.empty()) {
    const double h4[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};
    h.resize(std::size_t(group) * group);
    for (int i = 0; i < group; ++i)
      for (int j = 0; j < group; ++j) {
        double v = 1;
        for (int d = 0; d < 4; ++d) v *= h4[(i >> (2 * d)) & 3][(j >> (2 * d)) & 3] * 0.5;
        h[std::size_t(i) * group + j] = v;
      }
  }
  return h;
}

inline std::vector<double> rotate(const std::vector<double>& row) {
  const std::vector<double>& h = hadamard();
  std::vector<double> out(row.size());
  for (std::size_t g = 0; g < row.size() / group; ++g)
    for (int i = 0; i < group; ++i) {
      double sum = 0;
      for (int j = 0; j < group; ++j) sum += h[std::size_t(i) * group + j] * row[g * group + j];
      out[g * group + i] = sum;
    }
  return out;
}

inline std::vector<double> swiglu(const std::vector<double>& row) {
  std::vector<double> out(row.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = row[i] / (1 + std::exp(-row[i])) * row[out.size() + i];
  return out;
}

struct Products {
  int rows = 0, n = 0;
  std::vector<double> exact, floor;
};

inline Products products(const std::vector<std::vector<double>>& activations, const std::int8_t* w, const float* scale, int n, int k,
                         const std::vector<double>& bias) {
  Products out;
  out.rows = int(activations.size()), out.n = n;
  out.exact.resize(std::size_t(out.rows) * n), out.floor.resize(out.exact.size());
  std::vector<std::vector<double>> rotated;
  std::vector<std::vector<std::int8_t>> codes;
  std::vector<double> step;
  for (const std::vector<double>& row : activations) {
    rotated.push_back(rotate(row));
    double peak = 0;
    for (double v : rotated.back()) peak = std::max(peak, std::fabs(v));
    step.push_back(peak / 127);
    std::vector<std::int8_t> q(row.size());
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = std::int8_t(step.back() > 0 ? std::lrint(rotated.back()[i] / step.back()) : 0);
    codes.push_back(std::move(q));
  }
  auto work = [&](int begin, int end) {
    for (int col = begin; col < end; ++col) {
      const std::int8_t* weights = w + std::size_t(col) * k;
      for (int r = 0; r < out.rows; ++r) {
        double a[4] = {0, 0, 0, 0};
        std::int32_t integer = 0;
        for (int i = 0; i < k; i += 4)
          for (int j = 0; j < 4; ++j) {
            a[j] += rotated[r][i + j] * double(weights[i + j]);
            integer += std::int32_t(codes[r][i + j]) * std::int32_t(weights[i + j]);
          }
        const double add = bias.empty() ? 0 : bias[col];
        out.exact[std::size_t(r) * n + col] = double(scale[col]) * ((a[0] + a[1]) + (a[2] + a[3])) + add;
        out.floor[std::size_t(r) * n + col] = double(__bfloat162float(__float2bfloat16_rn(float(double(scale[col]) * step[r] * integer + add))));
      }
    }
  };
  const int threads = int(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back(work, int(std::int64_t(n) * t / threads), int(std::int64_t(n) * (t + 1) / threads));
  for (std::thread& thread : pool) thread.join();
  return out;
}

}  // namespace oracle
