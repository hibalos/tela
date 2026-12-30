#include "common/gpu_support.h"
#include "core/check.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using bf16 = __nv_bfloat16;

constexpr int k_default_width = 5376;
constexpr float eps = 1e-5f;
constexpr double floor_margin = 1.02;  // FP32 arithmetic flips a few BF16 roundings; the rest is the floor
constexpr std::uint64_t locked_hash = 0xa555cc8d74b6d5b7ull;  // the outputs of the build that cleared this file's checks, written down on purpose

struct Random {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uniform() { return float(next() >> 40) * (2.f / 16777216.f) - 1.f; }  // exact in FP32, in [-1, 1)
};

std::uint64_t hash = 14695981039346656037ull;

template <class T>
void lock(const std::vector<T>& values) {
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(values.data());
  for (std::size_t i = 0; i < values.size() * sizeof(T); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
}

template <class T>
std::vector<T> download_slice(const DeviceBuf<T>& device, std::size_t first, std::size_t count) {
  return test_gpu::download_vec<T>(device.ptr + first, count);
}

double rounded(double value) { return double(__bfloat162float(__float2bfloat16_rn(float(value)))); }

struct Error {
  double ours = 0, floor = 0, norm = 0;
  void add(double got, double want, double rounded_want) {
    ours += (got - want) * (got - want), floor += (rounded_want - want) * (rounded_want - want), norm += want * want;
  }
  void require_floor(const std::string& what, double margin) const {
    const double mine = std::sqrt(ours / norm), bar = std::sqrt(floor / norm) * margin;
    std::printf("  %-34s rel L2 %.3e  rounding floor %.3e  ratio %.4f\n", what.c_str(), mine, bar / margin, mine / (bar / margin));
    require(mine <= bar, what + ": over the rounding floor");
  }
};

std::vector<bf16> bf16_values(Random& random, std::size_t count, float scale, bool is_outlier, int w = k_default_width) {
  std::vector<bf16> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float big = is_outlier && (i % w) % 97 == 0 ? 40.f : 1.f;
    out[i] = __float2bfloat16_rn(random.uniform() * scale * big);
  }
  return out;
}

std::vector<float> float_values(Random& random, std::size_t count, float scale) {
  std::vector<float> out(count);
  for (float& value : out) value = random.uniform() * scale;
  return out;
}

void check_project(int n, int outputs, std::uint64_t seed, bool do_lock = true) {
  Random random{seed};
  const std::vector<float> curve = float_values(random, std::size_t(n) * 8, 1.f), bias = float_values(random, outputs, 1.f);
  const std::vector<bf16> w = bf16_values(random, std::size_t(outputs) * 8, 1.f, false);
  const DeviceBuf<float> d_curve(curve), d_bias(bias);
  const DeviceBuf<bf16> d_w(w);
  DeviceBuf<float> d_out(std::size_t(n) * outputs);
  norm::project_adaln(d_curve.ptr, n, d_w.ptr, d_bias.ptr, outputs, d_out.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<float> got = d_out.download();
  if (do_lock) lock(got);
  Error error;
  for (int r = 0; r < n; ++r)
    for (int o = 0; o < outputs; ++o) {
      double want = bias[o];
      for (int k = 0; k < 8; ++k) want += double(curve[r * 8 + k]) * double(__bfloat162float(w[std::size_t(o) * 8 + k]));
      error.add(got[std::size_t(r) * outputs + o], want, double(float(want)));
    }
  error.require_floor("project_adaln n=" + std::to_string(n) + " outputs=" + std::to_string(outputs), floor_margin);
}

void check_project_generic_case(int n, int outputs, int curve_dim, int curve_pad, int w_pad, std::uint64_t seed) {
  Random random{seed};
  const std::vector<float> curve = float_values(random, std::size_t(n) * curve_dim, 1.f);
  const std::vector<float> bias = float_values(random, outputs, 1.f);
  const std::vector<bf16> w = bf16_values(random, std::size_t(outputs) * curve_dim, 1.f, false);

  std::vector<float> padded_curve(std::size_t(curve_pad) + curve.size(), 0.f);
  std::copy(curve.begin(), curve.end(), padded_curve.begin() + curve_pad);
  std::vector<bf16> padded_w(std::size_t(w_pad) + w.size(), __float2bfloat16_rn(0.f));
  std::copy(w.begin(), w.end(), padded_w.begin() + w_pad);

  const DeviceBuf<float> d_curve(padded_curve), d_bias(bias);
  const DeviceBuf<bf16> d_w(padded_w);
  DeviceBuf<float> d_out(std::size_t(n) * outputs);
  norm::project_adaln(d_curve.ptr + curve_pad, n, d_w.ptr + w_pad, d_bias.ptr, outputs, d_out.ptr, nullptr, curve_dim);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<float> got = d_out.download();

  Error error;
  for (int r = 0; r < n; ++r) {
    for (int o = 0; o < outputs; ++o) {
      double want = bias[o];
      for (int k = 0; k < curve_dim; ++k) {
        want += double(curve[std::size_t(r) * curve_dim + k]) *
                double(__bfloat162float(w[std::size_t(o) * curve_dim + k]));
      }
      error.add(got[std::size_t(r) * outputs + o], want, double(float(want)));
    }
  }
  error.require_floor("project_adaln_gen r=" + std::to_string(curve_dim) + " n=" + std::to_string(n) +
                          " pad=" + std::to_string(curve_pad) + "/" + std::to_string(w_pad),
                      floor_margin);
}

void check_project_generic_and_guards(bool fast) {
  const int outputs = fast ? 1000 : 12288;
  const int n = fast ? 3 : 4;
  for (int rank : {1, 7, 12}) {
    check_project_generic_case(n, outputs, rank, 0, 0, 5000u + std::uint64_t(rank));
  }
  check_project_generic_case(n, outputs, 8, 1, 0, 5101u);
  check_project_generic_case(n, outputs, 8, 0, 1, 5102u);
  check_project_generic_case(n, outputs, 8, 1, 1, 5103u);

  const DeviceBuf<float> d_curve(std::vector<float>(16, 1.f)), d_bias(std::vector<float>(16, 0.f));
  const DeviceBuf<bf16> d_w(std::vector<bf16>(128, __float2bfloat16_rn(1.f)));
  DeviceBuf<float> d_out(16);
  norm::project_adaln(d_curve.ptr, 0, d_w.ptr, d_bias.ptr, 16, d_out.ptr, nullptr, 12);
  norm::project_adaln(d_curve.ptr, 2, d_w.ptr, d_bias.ptr, 0, d_out.ptr, nullptr, 12);
  CUDA_CHECK(cudaDeviceSynchronize());

  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, 1, d_w.ptr, d_bias.ptr, 16, d_out.ptr, nullptr, 0); }).empty(),
          "project_adaln curve_dim=0 must throw");
  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, 1, d_w.ptr, d_bias.ptr, 16, d_out.ptr, nullptr, -3); }).empty(),
          "project_adaln negative curve_dim must throw");
  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, -1, d_w.ptr, d_bias.ptr, 16, d_out.ptr, nullptr, 8); }).empty(),
          "project_adaln negative n must throw");
  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, 1, d_w.ptr, d_bias.ptr, -1, d_out.ptr, nullptr, 8); }).empty(),
          "project_adaln negative outputs must throw");
  require(!check::error_of([&] { norm::project_adaln(nullptr, 1, d_w.ptr, d_bias.ptr, 16, d_out.ptr, nullptr, 8); }).empty(),
          "project_adaln null curve must throw");
  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, 1, nullptr, d_bias.ptr, 16, d_out.ptr, nullptr, 8); }).empty(),
          "project_adaln null w must throw");
  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, 1, d_w.ptr, nullptr, 16, d_out.ptr, nullptr, 8); }).empty(),
          "project_adaln null bias must throw");
  require(!check::error_of([&] { norm::project_adaln(d_curve.ptr, 1, d_w.ptr, d_bias.ptr, 16, nullptr, nullptr, 8); }).empty(),
          "project_adaln null out must throw");
}

std::vector<norm::Range> make_ranges(Random& random, int rows, int mods) {
  std::vector<int> cuts{0};
  for (int i = 1; i < mods; ++i) cuts.push_back(1 + int(random.next() % std::uint64_t(rows - 4)));
  cuts.push_back(rows - 3);
  std::sort(cuts.begin(), cuts.end());
  std::vector<norm::Range> ranges;
  for (int i = 0; i < mods; ++i) {
    const int begin = cuts[i] + (i == 1 ? 1 : 0);
    if (begin < cuts[i + 1]) ranges.push_back({begin, cuts[i + 1], i});
  }
  return ranges;
}

const norm::Range* range_of(const std::vector<norm::Range>& ranges, int row) {
  for (const norm::Range& range : ranges)
    if (row >= range.begin && row < range.end) return &range;
  return nullptr;
}

std::vector<int> sample(int rows, const std::vector<norm::Range>& ranges) {
  std::vector<int> picked;
  const int stride = rows <= 20000 ? 1 : 997;
  for (int r = 0; r < rows; r += stride) picked.push_back(r);
  for (int r = 0; r < 64 && r < rows; ++r) picked.push_back(r), picked.push_back(rows - 1 - r);
  for (const norm::Range& range : ranges)
    for (int r : {range.begin - 1, range.begin, range.end - 1, range.end})
      if (r >= 0 && r < rows) picked.push_back(r);
  std::sort(picked.begin(), picked.end());
  picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
  return picked;
}

struct Rows {
  int rows, mods, stride;
  bool is_plain;
  std::uint64_t seed;
  int width = k_default_width;
  bool do_lock = true;
};

void check_rows(const Rows& c) {
  const int w = c.width;
  Random random{c.seed};
  const int pattern_rows = std::min(c.rows, 4096);
  const std::vector<bf16> x = bf16_values(random, std::size_t(pattern_rows) * w, 1.f, true, w);
  const std::vector<bf16> y = bf16_values(random, std::size_t(pattern_rows) * w, 3.f, true, w);
  const std::vector<bf16> weight = bf16_values(random, w, 1.f, false, w);
  const int table_stride = c.stride == 0 ? 0 : 6 * w;
  std::vector<float> table = float_values(random, std::size_t(c.mods) * 6 * w, 1.5f);
  if (c.is_plain) {
    std::fill(table.begin(), table.begin() + 2 * w, 0.f);
    std::fill(table.begin() + 2 * w, table.begin() + 3 * w, 1.f);
  }
  const std::vector<norm::Range> ranges = c.is_plain ? std::vector<norm::Range>{{0, c.rows, 0}} : make_ranges(random, c.rows, c.mods);
  const std::vector<int> picked = sample(c.rows, ranges);

  const std::size_t elems = std::size_t(c.rows) * w;
  DeviceBuf<bf16> d_x(elems), d_y(elems), d_out(elems);
  d_out.fill_byte(0x7F);
  for (int r = 0; r < c.rows; r += pattern_rows) {
    const std::size_t n = std::size_t(std::min(pattern_rows, c.rows - r)) * w;
    CUDA_CHECK(cudaMemcpy(d_x.ptr + std::size_t(r) * w, x.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y.ptr + std::size_t(r) * w, y.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
  }
  const DeviceBuf<bf16> d_weight(weight);
  const DeviceBuf<float> d_table(table);
  const DeviceBuf<norm::Range> d_ranges(ranges);
  const float *shift = d_table.ptr, *scale = d_table.ptr + w, *gate = d_table.ptr + 2 * w;

  norm::modulate(d_x.ptr, d_weight.ptr, eps, shift, scale, table_stride, d_ranges.ptr, int(ranges.size()), w, d_out.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  Error modulated, gated;
  std::vector<bf16> small_out, small_x;
  for (int row : picked) {
    const std::vector<bf16> got = download_slice(d_out, std::size_t(row) * w, w);
    const bf16* in = &x[std::size_t(row % pattern_rows) * w];
    const norm::Range* range = range_of(ranges, row);
    if (!range) {
      for (const bf16& value : got) require(std::memcmp(&value, "\x7F\x7F", 2) == 0, "modulate wrote a row no range covers: row " + std::to_string(row));
      continue;
    }
    double sum = 0;
    for (int i = 0; i < w; ++i) sum += double(__bfloat162float(in[i])) * double(__bfloat162float(in[i]));
    const double inverse = 1.0 / std::sqrt(sum / w + double(eps));
    const float* row_table = &table[std::size_t(range->mod) * table_stride];
    for (int i = 0; i < w; ++i) {
      const double want = double(__bfloat162float(in[i])) * inverse * double(__bfloat162float(weight[i])) * (1.0 + double(row_table[w + i])) + double(row_table[i]);
      modulated.add(__bfloat162float(got[i]), want, rounded(want));
    }
    if (c.rows <= 20000) small_out.insert(small_out.end(), got.begin(), got.end());
  }
  const std::string label = std::to_string(c.rows) + "x" + std::to_string(w) + ", " + std::to_string(c.mods) + " mod" + (c.stride ? "" : ", stride 0");
  modulated.require_floor("modulate " + label, floor_margin);
  if (c.do_lock) lock(small_out);

  norm::gate(d_x.ptr, d_y.ptr, gate, table_stride, d_ranges.ptr, int(ranges.size()), w, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (int row : picked) {
    const std::vector<bf16> got = download_slice(d_x, std::size_t(row) * w, w);
    const std::size_t at = std::size_t(row % pattern_rows) * w;
    const norm::Range* range = range_of(ranges, row);
    for (int i = 0; i < w; ++i) {
      if (!range) {
        require(std::memcmp(&got[i], &x[at + i], 2) == 0, "gate changed a row no range covers: row " + std::to_string(row));
        continue;
      }
      const double want = double(__bfloat162float(x[at + i])) +
                          double(__bfloat162float(y[at + i])) * double(table[std::size_t(range->mod) * table_stride + 2 * w + i]);
      gated.add(__bfloat162float(got[i]), want, rounded(want));
    }
    if (c.rows <= 20000) small_x.insert(small_x.end(), got.begin(), got.end());
  }
  gated.require_floor("gate " + label, floor_margin);
  if (c.do_lock) lock(small_x);
}

}  // namespace

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_norm", [fast] {
    if (fast) {
      check_project(2, 1000, 7, false);
      check_rows({.rows = 128, .mods = 3, .stride = 6 * k_default_width, .is_plain = false, .seed = 203u, .do_lock = false});
      check_rows({.rows = 128, .mods = 1, .stride = 0, .is_plain = true, .seed = 300u, .do_lock = false});
      for (int w : {1024, 2048, 3584, 5120})
        check_rows({.rows = 37, .mods = 2, .stride = 6 * w, .is_plain = false, .seed = 700u + std::uint64_t(w), .width = w, .do_lock = false});
    } else {
      for (int n : {1, 2, 4, 12}) check_project(n, 96768, 100 + n);
      check_project(3, 1000, 7);
      for (int mods : {1, 2, 3, 5, 12}) check_rows({.rows = 3000 + 37 * mods, .mods = mods, .stride = 6 * k_default_width, .is_plain = false, .seed = 200u + mods});
      check_rows({.rows = 2500, .mods = 1, .stride = 0, .is_plain = true, .seed = 300});
      check_rows({.rows = 410001, .mods = 12, .stride = 6 * k_default_width, .is_plain = false, .seed = 400});

      const bf16 dummy{};
      require(!check::error_of([&] { norm::modulate(&dummy, &dummy, eps, nullptr, nullptr, 0, nullptr, 0, 5375, nullptr, nullptr); }).empty(),
              "a width that is not a multiple of 8 must throw");
      std::printf("output hash %016llx (locked %016llx)\n", static_cast<unsigned long long>(hash), static_cast<unsigned long long>(locked_hash));
      require(hash == locked_hash, "outputs changed from the locked build: if on purpose, write the new hash into locked_hash");

      for (int w : {1024, 2048, 3584, 5120})
        check_rows({.rows = 137, .mods = 3, .stride = 6 * w, .is_plain = false, .seed = 700u + std::uint64_t(w), .width = w, .do_lock = false});
    }

    check_project_generic_and_guards(fast);

    {
      Random rnd{999};
      const int n_rows = fast ? 64 : 512;
      constexpr int n_mods = 24;
      const int stride = 6 * k_default_width;
      const std::vector<bf16> x = bf16_values(rnd, std::size_t(n_rows) * k_default_width, 1.f, true);
      const std::vector<bf16> y = bf16_values(rnd, std::size_t(n_rows) * k_default_width, 2.f, false);
      const std::vector<bf16> w = bf16_values(rnd, k_default_width, 1.f, false);
      const std::vector<float> tbl = float_values(rnd, std::size_t(n_mods) * stride, 1.f);
      std::vector<std::int32_t> row_mod(n_rows);
      std::vector<norm::Range> ranges;
      for (int r = 0; r < n_rows; ++r) {
        row_mod[r] = (r * 7 + 3) % n_mods;
        ranges.push_back({r, r + 1, row_mod[r]});
      }
      DeviceBuf<bf16> dx(x), dx2(x), dy(y), dw(w), do1(x.size()), do2(x.size());
      const DeviceBuf<float> dtbl(tbl);
      const DeviceBuf<norm::Range> drng(ranges);
      const DeviceBuf<std::int32_t> drm(row_mod);

      norm::modulate(dx.ptr, dw.ptr, eps, dtbl.ptr, dtbl.ptr + k_default_width, stride, drng.ptr, int(ranges.size()), k_default_width, do1.ptr, nullptr);
      norm::modulate_rows(dx.ptr, dw.ptr, eps, dtbl.ptr, dtbl.ptr + k_default_width, stride, drm.ptr, n_rows, k_default_width, do2.ptr, nullptr);
      norm::gate(dx.ptr, dy.ptr, dtbl.ptr + 2 * k_default_width, stride, drng.ptr, int(ranges.size()), k_default_width, nullptr);
      norm::gate_rows(dx2.ptr, dy.ptr, dtbl.ptr + 2 * k_default_width, stride, drm.ptr, n_rows, k_default_width, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());

      const std::vector<bf16> o1 = do1.download(), o2 = do2.download();
      const std::vector<bf16> g1 = dx.download(), g2 = dx2.download();
      require(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(bf16)) == 0, "modulate_rows bit-identical to modulate");
      require(std::memcmp(g1.data(), g2.data(), g1.size() * sizeof(bf16)) == 0, "gate_rows bit-identical to gate");
    }
  });
}
