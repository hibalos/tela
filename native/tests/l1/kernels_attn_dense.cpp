#include "common/attn_oracle.h"
#include "core/check.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;

const fs::path data = std::getenv("H3_DATA") ? fs::path(std::getenv("H3_DATA")) : fs::path{};
const fs::path dumps = data / "S1-01/h5-dumps/crush05-dump/dump";
const fs::path goldens = data / "pattn1/goldens";

using test_gpu::DeviceBuf;

float bf16(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Case {
  std::string name;
  int heads = 0, rows = 0;
  DeviceBuf<__nv_bfloat16> q, k, v;
  attn::Input input = attn::Input::centred;
};

Case upload(const std::string& name, const Safetensors& file) {
  const TensorView& q = file.at("q");
  Case c{name, int(q.shape[1]), int(q.shape[2])};
  auto put = [&](const char* key) {
    const TensorView& t = file.at(key);
    DeviceBuf<__nv_bfloat16> d(t.bytes / 2);
    CUDA_CHECK(cudaMemcpy(d.ptr, t.data, t.bytes, cudaMemcpyHostToDevice));
    return d;
  };
  c.q = put("q"), c.k = put("k"), c.v = put("v");
  const auto& names = file.names();
  if (std::find(names.begin(), names.end(), "is_centred") != names.end() &&
      *reinterpret_cast<const std::int32_t*>(file.at("is_centred").data) == 0)
    c.input = attn::Input::normed;
  return c;
}

struct Run {
  attn::Source src;
  DeviceBuf<std::int32_t> order;
  DeviceBuf<char> workspace;
  attn::DenseOperands ops;
  DeviceBuf<__nv_bfloat16> out;
};

Run prepare_run(attn::Path path, const Case& c) {
  Run r;
  r.src = {.q = c.q.ptr, .k = c.k.ptr, .v = c.v.ptr, .row_stride = attn::head_dim, .head_stride = 1LL * c.rows * attn::head_dim,
           .input = c.input, .queries = c.rows};
  std::vector<std::int32_t> order(std::size_t(c.heads) * c.rows);
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = std::int32_t(i % c.rows);
  r.order = DeviceBuf<std::int32_t>(order);
  r.workspace = DeviceBuf<char>(attn::dense_bytes(path, c.rows, c.heads));
  r.ops = attn::carve_dense(path, r.workspace.ptr, c.rows, c.heads);
  r.out = DeviceBuf<__nv_bfloat16>(std::size_t(c.rows) * c.heads * attn::head_dim);
  return r;
}

void launch(attn::Path path, const Case& c, const Run& r, attn::Shape shape) {
  attn::prepare_dense(path, r.src, r.order.ptr, c.rows, c.heads, r.ops, nullptr);
  attn::run_dense(path, r.src, r.order.ptr, c.rows, c.heads, r.ops, shape, r.out.ptr, nullptr);
}

std::uint64_t fnv1a(const std::vector<std::uint16_t>& x) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::uint16_t v : x) {
    h = (h ^ (v & 0xff)) * 1099511628211ull;
    h = (h ^ (v >> 8)) * 1099511628211ull;
  }
  return h;
}

double rel_l2(const double* want, int queries, auto&& got) {
  double diff = 0, norm = 0;
  for (int i = 0; i < queries; ++i)
    for (int d = 0; d < attn::head_dim; ++d) {
      const double w = want[std::size_t(i) * attn::head_dim + d], e = got(i, d) - w;
      diff += e * e, norm += w * w;
    }
  return std::sqrt(diff / norm);
}

const std::vector<attn::Shape> shapes = {{4, 3}, {8, 3}, {12, 2}, {12, 3}};

int verify_case(attn::Path path, const Case& c, const fs::path& oracle_file, const fs::path& ref_file, attn::Shape shape) {
  const Safetensors oracle(oracle_file), ref(ref_file);
  const TensorView& rows_t = oracle.at("rows");
  const int queries = int(rows_t.shape[0]);
  const auto* rows = reinterpret_cast<const std::int32_t*>(rows_t.data);
  const auto* want = reinterpret_cast<const double*>(oracle.at("oracle").data);
  const std::string arm = path == attn::Path::mma_fp8 ? "arm_sage_fp8" : path == attn::Path::mma_int8 ? "arm_kitchen_int8" : "arm_sage_lean";
  const bool has_arm = std::find(ref.names().begin(), ref.names().end(), arm) != ref.names().end();
  const auto* sage = has_arm ? reinterpret_cast<const std::uint16_t*>(ref.at(arm).data) : nullptr;

  Run r = prepare_run(path, c);
  launch(path, c, r, shape);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<std::uint16_t> out(std::size_t(c.rows) * c.heads * attn::head_dim), other(out.size());
  CUDA_CHECK(cudaMemcpy(out.data(), r.out.ptr, out.size() * 2, cudaMemcpyDeviceToHost));
  int failed = 0;
  for (attn::Shape s : shapes) {
    if (s.warps == shape.warps && s.stages == shape.stages) continue;
    launch(path, c, r, s);
    CUDA_CHECK(cudaMemcpy(other.data(), r.out.ptr, other.size() * 2, cudaMemcpyDeviceToHost));
    if (other != out) {
      ++failed;
      std::printf("  %s: shape %dx%d differs from %dx%d\n", c.name.c_str(), s.warps, s.stages, shape.warps, shape.stages);
    }
  }

  std::vector<double> ours(c.heads), bar(c.heads);
  for (int h = 0; h < c.heads; ++h) {
    const double* w = want + std::size_t(h) * queries * attn::head_dim;
    ours[h] = rel_l2(w, queries, [&](int i, int d) {
      return double(bf16(out[(std::size_t(rows[i]) * c.heads + h) * attn::head_dim + d]));
    });
    if (!has_arm) continue;
    const double sage_err = rel_l2(w, queries, [&](int i, int d) {
      return double(bf16(sage[(std::size_t(h) * queries + i) * attn::head_dim + d]));
    });
    const double floor = rel_l2(w, queries, [&](int i, int d) {
      return double(float(__nv_bfloat16(float(w[std::size_t(i) * attn::head_dim + d]))));
    });
    bar[h] = sage_err + floor;
    if (!(ours[h] <= bar[h])) {
      ++failed;
      std::printf("  %s head %d: rel L2 %.3e > bar %.3e (Sage %.3e + floor %.3e)\n", c.name.c_str(), h, ours[h], bar[h], sage_err, floor);
    }
  }
  auto median = [](std::vector<double> x) {
    std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
    return x[x.size() / 2];
  };
  const char* label = path == attn::Path::mma_fp8 ? "mma_fp8" : path == attn::Path::mma_int8 ? "mma_int8" : "mma_int8_f16";
  if (!has_arm) {
    std::printf("%s %s: rows %d heads %d: missing reference arm %s in %s\n", label, c.name.c_str(), c.rows, c.heads,
                arm.c_str(), parse::utf8_from_path(ref_file).c_str());
    return 1;
  }
  std::printf("%s %s: rows %d heads %d: rel L2 median %.3e max %.3e, bar median %.3e; %d of %d heads over; hash %016llx\n", label,
              c.name.c_str(), c.rows, c.heads, median(ours), *std::max_element(ours.begin(), ours.end()), median(bar), failed,
              c.heads, (unsigned long long)fnv1a(out));
  return failed;
}

}  // namespace

int main() {
  return test_gpu::run("kernels_attn_dense", [] {
    const gpu::Facts facts = gpu::read(0);
    if (!fs::exists(goldens)) throw check::Skip{goldens.string() + " is missing (attn-1's goldens)"};
    int failed = 0, verified = 0;
    for (attn::Path path : {attn::Path::mma_int8_f16, attn::Path::mma_fp8, attn::Path::mma_int8}) {
      const bool expect_supported = (path == attn::Path::mma_fp8) ? (facts.cc >= 89) : true;
      check::require(gpu::supported(path, facts) == expect_supported,
                     "attn::Path support must match SM capability");
      if (!expect_supported) continue;
      if (const char* only_path = std::getenv("H3_PATH")) {
        const char* pname = path == attn::Path::mma_fp8 ? "mma_fp8" : path == attn::Path::mma_int8 ? "mma_int8" : "mma_int8_f16";
        if (std::strcmp(only_path, pname) != 0) continue;
      }
      const attn::Shape shape = attn::pick_shape(path, {facts.sms, facts.smem_per_sm, facts.l2});
      auto run = [&](const std::string& name, const fs::path& inputs) {
        const fs::path oracle = goldens / (name + ".oracle.safetensors"), ref = goldens / (name + ".ref.safetensors");
        if (!fs::exists(inputs) || !fs::exists(oracle) || !fs::exists(ref)) {
          std::printf("%s: skipped, %s or its goldens are missing\n", name.c_str(),
                      parse::utf8_from_path(inputs).c_str());
          return;
        }
        Case c = upload(name, Safetensors(inputs));
        failed += verify_case(path, c, oracle, ref, shape);
        ++verified;
      };
      for (int block : {0, 1, 24, 49}) {
        const std::string name = "dense_s0_b" + std::to_string(block);
        const fs::path own = goldens / (name + ".inputs.safetensors");
        run(name, fs::exists(own) ? own : dumps / "step0" / ("block" + std::to_string(block) + ".safetensors"));
      }
      for (const char* stress : {"long_real", "long_noise", "sink12"})
        run(std::string("stress_") + stress, goldens / ("stress_" + std::string(stress) + ".inputs.safetensors"));
    }
    if (verified == 0) throw check::Skip{"no dense attention golden fixtures found in " + goldens.string()};
    check::require(failed == 0, std::to_string(failed) + " failing dense attention cases");
  });
}
