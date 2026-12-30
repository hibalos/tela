#include "common/l0_harness.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace tela::test::l0;

void test_device_array_guards_and_graph_parity() {
  GpuContext ctx;
  TELA_TEST_CHECK(ctx.facts.cc > 0);
  TELA_TEST_CHECK(static_cast<bool>(ctx.stream));

  VramScope vram;
  {
    auto uninit_arr = DeviceArray<float>::uninit(32);
    TELA_TEST_EQ(uninit_arr.count(), std::size_t{32});
    TELA_TEST_EQ(uninit_arr.bytes(), std::size_t{32} * sizeof(float));

    auto zero_arr = DeviceArray<float>::zeroed(32);
    const std::vector<float> zero_host = zero_arr.download();
    for (float v : zero_host) TELA_TEST_EQ(v, 0.0f);

    Rng rng(0x12345678ULL);
    const std::vector<float> src = randn(rng, 64, 0.5);
    auto guarded_arr = DeviceArray<float>::guarded(src.size(), 512, 0xA5);
    TELA_TEST_CHECK(guarded_arr.is_guarded());
    guarded_arr.upload(src);
    guarded_arr.check_guards("l0_harness_smoke::guarded");

    const std::vector<float> dst = guarded_arr.download();
    const std::vector<double> ref = to_f64(src);
    TELA_TEST_NEAR(max_abs(dst, ref), 0.0, 0.0);
    TELA_TEST_NEAR(rel_l2(dst, ref), 0.0, 0.0);
    TELA_TEST_NEAR(cosine(dst, ref), 1.0, 1e-12);
    TELA_TEST_NEAR(rms_ratio(dst, ref), 1.0, 1e-12);

    OracleCheck checker{"roundtrip", 0.0, 0.0, 0.0};
    TELA_TEST_CHECK(checker(dst, ref));

    Fnv64 h1;
    Fnv64 h2;
    h1.add(src);
    h2.add(dst);
    TELA_TEST_EQ(h1.value(), h2.value());

    auto bad_back = DeviceArray<float>::guarded(16, 512, 0xA5);
    CUDA_CHECK(cudaMemset(reinterpret_cast<std::uint8_t*>(bad_back.get()) + bad_back.bytes(), 0x5A, 1));
    tela::gpu::sync_setup(nullptr);
    TELA_TEST_THROWS(bad_back.check_guards("l0_harness_smoke::oob_back"), tela::test::Failure);

    auto bad_front = DeviceArray<float>::guarded(16, 512, 0xA5);
    CUDA_CHECK(cudaMemset(reinterpret_cast<std::uint8_t*>(bad_front.get()) - 1, 0x5A, 1));
    tela::gpu::sync_setup(nullptr);
    TELA_TEST_THROWS(bad_front.check_guards("l0_harness_smoke::oob_front"), tela::test::Failure);

    auto graph_out = DeviceArray<float>::guarded(src.size(), 512, 0xA5);
    auto scratch = DeviceArray<float>::uninit(src.size());
    verify_graph_capture_parity(
        ctx.stream.get(),
        [&] {
          CUDA_CHECK(cudaMemcpyAsync(scratch.get(), guarded_arr.get(), guarded_arr.bytes(),
                                     cudaMemcpyDeviceToDevice, ctx.stream.get()));
          CUDA_CHECK(cudaMemcpyAsync(graph_out.get(), scratch.get(), scratch.bytes(),
                                     cudaMemcpyDeviceToDevice, ctx.stream.get()));
        },
        graph_out, [&] { scratch.poison_nan(ctx.stream.get()); });
    TELA_TEST_NEAR(max_abs(graph_out.download(), ref), 0.0, 0.0);

    ctx.sync();
  }
  vram.check_clean("l0_harness_smoke");
}

}  // namespace

int main() {
  return run_gpu("l0_harness_smoke", [] {
    test_device_array_guards_and_graph_parity();
  });
}
