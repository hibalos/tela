#include "common/test_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

constexpr int heads = 56;
constexpr float topk = 0.2f;  // the default render's share of video key tiles

template <class T>
test_gpu::DeviceBuf<T> upload(const TensorView& view) {
  test_gpu::DeviceBuf<T> device(view.bytes / sizeof(T));
  CUDA_CHECK(cudaMemcpy(device.ptr, view.data, view.bytes, cudaMemcpyHostToDevice));
  return device;
}

struct Case {
  std::string name;
  int rows = 0, video_tokens = 0;
  test_gpu::DeviceBuf<__nv_bfloat16> q, k, v, out;
  test_gpu::DeviceBuf<std::int32_t> query_permutation, key_permutation;
  test_gpu::DeviceBuf<std::byte> workspace;

  Case(const std::string& label, const Safetensors& file) : name(label) {
    const TensorView& shape = file.at("q");
    require(shape.shape.size() == 4 && shape.shape[2] == heads && shape.shape[3] == attn::head_dim, name + ": q is not [1, rows, 56, 128]");
    rows = int(shape.shape[1]);
    video_tokens = int(file.at("query_permutation").shape[2]);
    q = upload<__nv_bfloat16>(shape);
    k = upload<__nv_bfloat16>(file.at("k"));
    v = upload<__nv_bfloat16>(file.at("v"));
    query_permutation = upload<std::int32_t>(file.at("query_permutation"));
    key_permutation = upload<std::int32_t>(file.at("key_permutation"));
    out = test_gpu::DeviceBuf<__nv_bfloat16>(std::size_t(rows) * heads * attn::head_dim);
    workspace = test_gpu::DeviceBuf<std::byte>(attn::spark_bytes(rows, heads));
  }
  Case(const Case&) = delete;

  attn::Source source() const {
    return {.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = 1LL * heads * attn::head_dim, .head_stride = attn::head_dim,
            .input = attn::Input::normed, .queries = rows};
  }
  attn::SparkArgs args() const {
    return {.rows = rows, .heads = heads, .video_tokens = video_tokens, .topk = topk,
            .query_permutation = query_permutation.ptr, .key_permutation = key_permutation.ptr};
  }
  void run() const { attn::spark::attend(source(), args(), workspace.ptr, out.ptr, nullptr); }
};

float bf16_value(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct CompareStats {
  std::size_t differ = 0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  std::vector<std::uint16_t> got;
};

CompareStats compare(const Case& c, const Safetensors& file) {
  c.run();
  CUDA_CHECK(cudaDeviceSynchronize());
  const TensorView& want = file.at("attn_core");
  require(want.bytes == std::size_t(c.rows) * heads * attn::head_dim * 2, c.name + ": attn_core has another size than q");
  CompareStats st;
  st.got.resize(want.bytes / 2);
  CUDA_CHECK(cudaMemcpy(st.got.data(), c.out.ptr, want.bytes, cudaMemcpyDeviceToHost));
  const auto* ref = reinterpret_cast<const std::uint16_t*>(want.data);
  std::size_t first = st.got.size();
  double err_sq = 0.0, ref_sq = 0.0;
  for (std::size_t i = 0; i < st.got.size(); ++i) {
    const double g = bf16_value(st.got[i]), r = bf16_value(ref[i]);
    const double d = g - r;
    err_sq += d * d;
    ref_sq += r * r;
    if (st.got[i] == ref[i]) continue;
    if (!st.differ++) first = i;
    st.max_abs = std::max(st.max_abs, std::fabs(d));
  }
  st.rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : 0.0;
  if (st.differ) {
    const std::size_t row = first / (heads * attn::head_dim), head = first / attn::head_dim % heads, channel = first % attn::head_dim;
    std::printf("%s: rel L2 %.3e, %zu of %zu differ (max abs %.3e); first at (%zu,%zu,%zu): %.6f vs %.6f\n",
                c.name.c_str(), st.rel_l2, st.differ, st.got.size(), st.max_abs, row, head, channel,
                bf16_value(st.got[first]), bf16_value(ref[first]));
  } else {
    std::printf("%s: rows %d, video %d: all %zu values equal the dumped attn_core (rel L2 0)\n",
                c.name.c_str(), c.rows, c.video_tokens, st.got.size());
  }
  return st;
}

}  // namespace

int main() {
  return test_gpu::run("kernels_attn_spark", [] {
    const gpu::Facts facts = gpu::read(0);
    const bool use_fp8 = facts.cc >= 89;
    const double rel_bar = use_fp8 ? 2.5e-2 : 2.5e-3;
    std::size_t differ = 0, over_bar = 0;
    double worst_rel = 0.0;
    int cases = 0;
    std::vector<std::uint16_t> s2_b0_self;
    const std::filesystem::path dumps = check::data("S1-01/h5-dumps/crush05-dump/dump");
    for (int step : {2, 5})
      for (int block : {0, 1, 24, 49}) {
        const Safetensors file(dumps / ("step" + std::to_string(step)) / ("block" + std::to_string(block) + ".safetensors"));
        const Case c("spark_s" + std::to_string(step) + "_b" + std::to_string(block), file);
        CompareStats st = compare(c, file);
        differ += st.differ, ++cases;
        worst_rel = std::max(worst_rel, st.rel_l2);
        if (st.rel_l2 > rel_bar) ++over_bar;
        if (step == 2 && block == 0) s2_b0_self = std::move(st.got);
      }
    const Safetensors big(check::data("S1-01/h3-nsys/crush092-nsys/dump/step2/block0.safetensors"));
    const Case c("spark_s2_b0_092mp", big);
    const CompareStats st = compare(c, big);
    differ += st.differ, ++cases;
    worst_rel = std::max(worst_rel, st.rel_l2);
    if (st.rel_l2 > rel_bar) ++over_bar;
    const Safetensors f0(check::data("S1-01/h5-dumps/crush05-dump/dump/step2/block0.safetensors"));
    const Case c0("spark_s2_b0_ordered", f0);
    const int rows = c0.rows, vt = c0.video_tokens;
    const int active = ((vt + attn::tile - 1) / attn::tile) * attn::tile;  // full tiles covering video so anchor stays bit-exact
    const int rem = rows - active;
    std::vector<std::int32_t> h_order(std::size_t(heads) * rows);
    for (int h = 0; h < heads; ++h) {
      for (int s = 0; s < active; ++s) h_order[std::size_t(h) * rows + s] = (s + 37 * h + 13) % active;
      for (int s = active; s < rows; ++s) h_order[std::size_t(h) * rows + s] = active + ((s - active + 19 * h + 7) % rem);
    }
    auto permute_to_engine = [&](const TensorView& tv) {
      std::vector<std::uint16_t> dst(tv.bytes / 2);
      const auto* src_p = reinterpret_cast<const std::uint16_t*>(tv.data);
      for (int h = 0; h < heads; ++h)
        for (int s = 0; s < rows; ++s) {
          const int e = h_order[std::size_t(h) * rows + s];
          std::memcpy(&dst[(std::size_t(e) * heads + h) * attn::head_dim],
                      &src_p[(std::size_t(s) * heads + h) * attn::head_dim], attn::head_dim * 2);
        }
      return dst;
    };
    const auto hq = permute_to_engine(f0.at("q")), hk = permute_to_engine(f0.at("k")), hv = permute_to_engine(f0.at("v"));
    const std::size_t bytes = hq.size() * 2;
    test_gpu::DeviceBuf<__nv_bfloat16> dq(hq.size()), dk(hk.size()), dv(hv.size()), dout(hq.size());
    test_gpu::DeviceBuf<std::int32_t> dorder(h_order);
    CUDA_CHECK(cudaMemcpy(dq.ptr, hq.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.ptr, hk.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.ptr, hv.data(), bytes, cudaMemcpyHostToDevice));
    attn::Source src_eng{.q = dq.ptr, .k = dk.ptr, .v = dv.ptr, .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim, .input = attn::Input::normed, .queries = rows};
    attn::spark::run_spark_ordered(src_eng, c0.args(), dorder.ptr, c0.workspace.ptr, dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> got(hq.size());
    CUDA_CHECK(cudaMemcpy(got.data(), dout.ptr, bytes, cudaMemcpyDeviceToHost));
    const auto* ref = s2_b0_self.data();
    std::size_t order_diff = 0;
    for (int h = 0; h < heads; ++h)
      for (int s = 0; s < rows; ++s) {
        const int e = h_order[std::size_t(h) * rows + s];
        const std::size_t g_off = (std::size_t(e) * heads + h) * attn::head_dim;
        const std::size_t r_off = (std::size_t(s) * heads + h) * attn::head_dim;
        for (int d = 0; d < attn::head_dim; ++d)
          if (got[g_off + d] != ref[r_off + d]) ++order_diff;
      }
    const std::uint16_t sentinel = 0xBEEFu;
    std::vector<std::uint16_t> init_out(hq.size(), sentinel);
    CUDA_CHECK(cudaMemcpy(dout.ptr, init_out.data(), bytes, cudaMemcpyHostToDevice));
    src_eng.queries = active;
    attn::spark::run_spark_ordered(src_eng, c0.args(), dorder.ptr, c0.workspace.ptr, dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), dout.ptr, bytes, cudaMemcpyDeviceToHost));
    std::size_t partial_diff = 0, sentinel_diff = 0;
    for (int h = 0; h < heads; ++h) {
      for (int s = 0; s < active; ++s) {
        const int e = h_order[std::size_t(h) * rows + s];
        const std::size_t g_off = (std::size_t(e) * heads + h) * attn::head_dim;
        const std::size_t r_off = (std::size_t(s) * heads + h) * attn::head_dim;
        for (int d = 0; d < attn::head_dim; ++d)
          if (got[g_off + d] != ref[r_off + d]) ++partial_diff;
      }
      for (int e = active; e < rows; ++e) {
        const std::size_t g_off = (std::size_t(e) * heads + h) * attn::head_dim;
        for (int d = 0; d < attn::head_dim; ++d)
          if (got[g_off + d] != sentinel) ++sentinel_diff;
      }
    }
    std::printf("spark_s2_b0_ordered: order_diff %zu, partial_diff %zu, sentinel_diff %zu\n",
                order_diff, partial_diff, sentinel_diff);
    if (order_diff + partial_diff + sentinel_diff) ++over_bar;
    differ += order_diff + partial_diff + sentinel_diff;
    std::printf("kernels_attn_spark: %d cases, worst rel L2 %.3e (bar %.3e), %zu over bar, %zu differ, cc %d (%s)\n",
                cases, worst_rel, rel_bar, over_bar, differ, facts.cc, use_fp8 ? "fp8" : "int8");
    require(over_bar == 0, "Spark output exceeded rel L2 bar or failed ordered/partial/sentinel bit-exactness");
  });
}
