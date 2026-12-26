#include "common/test_support.h"
#include "samples.h"

#include <cmath>
#include <limits>
#include <optional>
#include <string>

using namespace tela;

int main() {
  return check::run("bench_samples", [] {
    const bench::Sample no_memory{0.0, 1500, 60.0, 45, {}};
    const bench::Sample small{0.5, 1900, 70.5, 50, 4096u};
    const bench::Sample large{1.0, 2400, 80.0, 58, 12288u};

    const bench::Stats stats = bench::stats_of({{no_memory, small, large, no_memory}, 0.0});
    check::require(stats.peak_mib == 12288u, "peak_mib is the largest sample that has one, got " + bench::json_number(stats.peak_mib));
    check::require(stats.max_watts == 80.0 && stats.min_mhz == 1500u && stats.max_celsius == 58u && stats.mean_mhz == 1825.0,
                   "the counters every sample has are still reduced over all samples");

    const bench::Stats single = bench::stats_of({{small}, 12.5});
    check::require(single.max_watts == 70.5 && single.min_mhz == 1900u && single.mean_mhz == 1900.0 &&
                       single.max_celsius == 50u && single.peak_mib == 4096u,
                   "1-sample trace preserves exact counters");

    const bench::Stats empty = bench::stats_of({{}, 0.0});
    check::require(empty.max_watts == 0.0 && empty.max_celsius == 0u && !empty.peak_mib &&
                       empty.min_mhz == ~0u && std::isnan(empty.mean_mhz),
                   "empty trace leaves counters at identity and mean_mhz NaN");

    const bench::Sample huge_a{0.0, 3000000000u, 350.0, 72, 24576u};
    const bench::Sample huge_b{1.0, 3000000000u, 355.0, 75, 24576u};
    const bench::Stats huge = bench::stats_of({{huge_a, huge_b}, 0.0});
    check::require(huge.mean_mhz == 3000000000.0 && huge.min_mhz == 3000000000u,
                   "double accumulation prevents 32-bit unsigned wrap on large clock values");

    const bench::Stats none = bench::stats_of({{no_memory, no_memory}, 0.0});
    check::require(!none.peak_mib, "a device without memory info reports no peak, got " + bench::json_number(none.peak_mib));

    check::require(bench::json_number(none.peak_mib) == "null" && bench::json_number(stats.peak_mib) == "12288",
                   "an absent counter prints as null and a present one as a whole number");
    check::require(bench::json_number(std::optional<double>(149.999)) == "150" &&
                       bench::json_number(std::optional<double>(0.0)) == "0" &&
                       bench::json_number(std::optional<double>()) == "null",
                   "json_number rounds to a whole number and prints an empty optional as null");
    check::require(!bench::json_number(std::optional<double>(std::numeric_limits<double>::quiet_NaN())).empty() &&
                       !bench::json_number(std::optional<double>(std::numeric_limits<double>::infinity())).empty(),
                   "json_number handles NaN/Inf without throwing");
  });
}
