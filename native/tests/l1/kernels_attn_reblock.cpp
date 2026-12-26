#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/attn/spark/reblock.h"
#include "common/reblock_probe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace tela;

namespace {

constexpr int heads = 56, dim = 128;
const std::filesystem::path dumps = "S1-01/h5-dumps/crush05-dump/dump";

struct Case {
  std::string name;
  std::filesystem::path dump;
  int tokens;
};

using test_gpu::DeviceBuf;

float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

std::vector<double> exact_factor(const __nv_bfloat16* q, const std::vector<std::int32_t>& samples, int head) {
  std::vector<double> m(dim * dim, 0.0);
  std::vector<double> row(dim);
  for (const std::int32_t s : samples) {
    for (int i = 0; i < dim; ++i) row[i] = to_float(q[(std::size_t(s) * heads + head) * dim + i]);
    for (int i = 0; i < dim; ++i)
      for (int j = 0; j <= i; ++j) m[i * dim + j] += row[i] * row[j];
  }
  double trace = 0;
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j <= i; ++j) m[i * dim + j] /= double(samples.size());
    trace += m[i * dim + i];
  }
  for (int i = 0; i < dim; ++i) m[i * dim + i] += 1e-3 * trace / dim;
  for (int j = 0; j < dim; ++j) {
    for (int k = 0; k < j; ++k) m[j * dim + j] -= m[j * dim + k] * m[j * dim + k];
    m[j * dim + j] = std::sqrt(m[j * dim + j]);
    for (int i = j + 1; i < dim; ++i) {
      for (int k = 0; k < j; ++k) m[i * dim + j] -= m[i * dim + k] * m[j * dim + k];
      m[i * dim + j] /= m[j * dim + j];
    }
  }
  return m;
}

int flips(const __nv_bfloat16* factor, const std::vector<std::vector<double>>& exact) {
  int count = 0;
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < dim; ++i)
      for (int j = 0; j <= i; ++j) {
        const __nv_bfloat16 want = __float2bfloat16_rn(float(exact[h][i * dim + j]));
        count += std::memcmp(&want, &factor[(std::size_t(h) * dim + i) * dim + j], sizeof want) != 0;
      }
  return count;
}

struct Verdict {
  int identical_heads = 0, bad_heads = 0, moved_rows = 0;
  double worst_head = 100.0;
  float worst_margin = 0.f, worst_bad_margin = 0.f;
  std::string off;  // unforced: the heads that are not identical, with their share of rows in the dumped block
};

Verdict compare(const std::vector<std::int32_t>& mine, const std::vector<std::int32_t>& dumped, int tokens) {
  Verdict verdict;
  std::vector<int> block_of(tokens);
  for (int h = 0; h < heads; ++h) {
    const std::int32_t* a = &mine[std::size_t(h) * tokens];
    const std::int32_t* b = &dumped[std::size_t(h) * tokens];
    for (int p = 0; p < tokens; ++p) block_of[b[p]] = p / 64;
    int moved = 0;
    for (int p = 0; p < tokens; ++p) moved += block_of[a[p]] != p / 64;
    const double share = 100.0 * (tokens - moved) / tokens;
    if (std::equal(a, a + tokens, b)) ++verdict.identical_heads;
    else verdict.off += " " + std::to_string(h) + ":" + std::to_string(share).substr(0, 5);
    verdict.moved_rows += moved;
    verdict.worst_head = std::min(verdict.worst_head, share);
  }
  return verdict;
}

Verdict forced(const std::vector<float>& margin, int slot, int tokens) {
  Verdict verdict;
  for (int h = 0; h < heads; ++h) {
    int moved = 0;
    float worst = 0.f;
    for (int r = 0; r < tokens; ++r) {
      const float gap = margin[(std::size_t(h) * tokens + r) * 2 + slot];
      if (gap < std::numeric_limits<float>::infinity()) ++moved, worst = std::max(worst, gap);
    }
    const double share = 100.0 * (tokens - moved) / tokens;
    const bool is_bad = share < 99.0;
    (is_bad ? verdict.worst_bad_margin : verdict.worst_margin) = std::max(is_bad ? verdict.worst_bad_margin : verdict.worst_margin, worst);
    verdict.bad_heads += is_bad;
    verdict.moved_rows += moved;
    verdict.worst_head = std::min(verdict.worst_head, share);
  }
  return verdict;
}

}  // namespace

int main() {
  return test_gpu::run("plan_reblock", [] {
    const char* variant_env = std::getenv("H3_FACTOR");
    const std::string variant = variant_env ? variant_env : "factor8";
    std::vector<Case> cases;
    for (const int step : {2, 5})
      for (const int block : {0, 1, 24, 49})
        cases.push_back({"crush05-step" + std::to_string(step) + "-block" + std::to_string(block),
                         check::data(dumps / ("step" + std::to_string(step)) / ("block" + std::to_string(block) + ".safetensors")), 16500});
    cases.push_back({"crush092-step2-block0", check::data("S1-01/h3-nsys/crush092-nsys/dump/step2/block0.safetensors"), 26026});

    if (const char* only = std::getenv("H3_ONLY"))
      std::erase_if(cases, [&](const Case& c) { return c.name != only; });
    cudaStream_t stream = nullptr;
    int metric_ours = 0, metric_reference = 0, bad_root = 0, bad_below = 0;
    float worst_root = 0.f, worst_below = 0.f, worst_bad = 0.f;
    for (const Case& c : cases) {
      const Safetensors dump(c.dump), reference(check::data("pS2-02-3/factors/" + c.name + ".safetensors"));
      const int tokens = c.tokens;
      const std::size_t prefix = std::size_t(tokens) * heads * dim, perms = std::size_t(heads) * tokens;
      const auto* q = reinterpret_cast<const __nv_bfloat16*>(dump.at("q").data);
      DeviceBuf<__nv_bfloat16> d_q(prefix), d_k(prefix);
      d_q.upload(q, prefix);
      d_k.upload(reinterpret_cast<const __nv_bfloat16*>(dump.at("k").data), prefix);
      std::vector<std::int32_t> identity(tokens);
      std::iota(identity.begin(), identity.end(), 0);
      const std::vector<std::int32_t> samples = attn::hilbert_samples({1, 1, tokens});
      check::require(samples == check::read<std::int32_t>(reference, "samples"), c.name + ": hilbert_samples differs from Spark's metric rows");
      DeviceBuf<std::int32_t> d_rows(identity), d_samples(samples);

      attn::Source src;
      src.q = d_q.ptr;
      src.k = d_k.ptr;
      src.row_stride = std::size_t(heads) * dim;
      src.head_stride = dim;
      src.input = attn::Input::normed;
      const attn::Domain domain{d_rows.ptr, d_samples.ptr, tokens, heads};

      DeviceBuf<__nv_bfloat16> d_factor(std::size_t(heads) * dim * dim);
      attn::fit_factor(src, domain, d_factor.ptr, stream);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<std::vector<double>> exact;
      for (int h = 0; h < heads; ++h) exact.push_back(exact_factor(q, samples, h));
      const std::vector<__nv_bfloat16> theirs = check::read<__nv_bfloat16>(reference, variant);
      const int our_flips = flips(d_factor.download().data(), exact), their_flips = flips(theirs.data(), exact);
      metric_ours += our_flips, metric_reference += their_flips;

      const auto* dumped_ptr = reinterpret_cast<const std::int32_t*>(dump.at("key_permutation").data);
      const std::vector<std::int32_t> dumped(dumped_ptr, dumped_ptr + perms);
      DeviceBuf<__nv_bfloat16> d_reference(theirs);
      DeviceBuf<std::int32_t> d_dumped(dumped);
      DeviceBuf<unsigned char> d_scratch(attn::reblock_bytes(tokens, heads));
      DeviceBuf<std::int32_t> d_perm(perms);
      const std::vector<float> infinite(perms * 2, std::numeric_limits<float>::infinity());
      DeviceBuf<float> d_margin(infinite);
      const auto run = [&](const __nv_bfloat16* factor, const std::int32_t* teacher) {
        d_margin.upload(infinite);
        attn::reblock_probed(src, domain, factor, d_scratch.ptr, d_perm.ptr, d_perm.ptr, d_margin.ptr, teacher, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        return std::make_pair(d_perm.download(), d_margin.download());
      };

      const auto [free_perm, free_margin] = run(d_reference.ptr, nullptr);
      const Verdict unforced = compare(free_perm, dumped, tokens);
      const auto [forced_perm, forced_margin] = run(d_reference.ptr, d_dumped.ptr);
      const Verdict root = forced(forced_margin, 0, tokens), below = forced(forced_margin, 1, tokens);
      const auto [own_perm, own_margin] = run(nullptr, nullptr);
      const Verdict own = compare(own_perm, dumped, tokens);
      bad_root += root.bad_heads, bad_below += below.bad_heads;
      worst_root = std::max(worst_root, root.worst_margin), worst_below = std::max(worst_below, below.worst_margin);
      worst_bad = std::max(worst_bad, std::max(root.worst_bad_margin, below.worst_bad_margin));
      std::printf("%s: metric flips ours %d reference %d | teacher-forced rows cut the other way: root %d (worst head %.2f %%, worst margin %.1e), below %d (worst head %.2f %%, worst margin %.1e, in heads over 1 %% %.1e)\n"
                  "    unforced with the reference factor: %d/%d heads identical, worst head %.2f %%, off:%s\n"
                  "    unforced with our factor: %d/%d heads identical, worst head %.2f %%\n",
                  c.name.c_str(), our_flips, their_flips, root.moved_rows, root.worst_head, double(root.worst_margin), below.moved_rows, below.worst_head,
                  double(below.worst_margin), double(below.worst_bad_margin), unforced.identical_heads, heads, unforced.worst_head, unforced.off.c_str(), own.identical_heads, heads, own.worst_head);
    }
    const double quantum = 4.0 / double((std::int64_t(1) << 17) - 1);
    std::printf("metric flips over all cases: ours %d, reference %d | heads over 1 %% of rows cut the other way: root %d, below %d | worst margin of such a row in the other heads: root %.2e, below %.2e; in heads over 1 %%: %.2e (one key quantum %.2e)\n",
                metric_ours, metric_reference, bad_root, bad_below, double(worst_root), double(worst_below), double(worst_bad), quantum);
    check::require(metric_ours <= metric_reference + 2 * std::sqrt(double(metric_reference)), "our metric factor rounds away from FP64 more often than the reference's");
    check::require(bad_root == 0, std::to_string(bad_root) + " heads cut over 1 % of their rows the other way than the dump at the root");
    check::require(worst_root <= float(quantum), "a row is cut the other way than the dump's at the root while far from its cutoff");
    check::require(100 * bad_below <= int(cases.size()) * heads, std::to_string(bad_below) + " heads cut over 1 % of their rows the other way than the dump below the root");
  });
}
