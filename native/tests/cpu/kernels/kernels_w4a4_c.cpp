#include "common/test_support.h"
#include "tela/w4a4_c.h"
#include "kernels/linear/linear.h"

#include <cstring>
#include <string>

using namespace tela;
using check::require;

int main() {
  return check::run("kernels_w4a4_c", [] {
    require(tela_w4a4_abi_version() == TELA_W4A4_ABI_VERSION && TELA_W4A4_ABI_VERSION == 1u,
            "unexpected tela_w4a4_abi_version");

    const std::size_t s256 = tela_w4a4_scratch_bytes(4096, 5376, 32, 256);
    const std::size_t e256 = linear::int4::coded_bytes(linear::Input::plain, 4096, 5376, 32, 256);
    require(s256 == e256 && s256 > 0, "w4a4 scratch_bytes mismatch for g=256/r=32");
    require(std::strlen(tela_w4a4_last_error()) == 0, "last_error should be empty after valid scratch_bytes");

    const std::size_t s128 = tela_w4a4_scratch_bytes(4096, 5376, 64, 128);
    const std::size_t e128 = linear::int4::coded_bytes(linear::Input::plain, 4096, 5376, 64, 128);
    require(s128 == e128 && s128 > 0, "w4a4 scratch_bytes mismatch for g=128/r=64");
    require(tela_w4a4_scratch_bytes(0, 5376, 32, 256) == 0, "w4a4 m=0 scratch_bytes must be 0");

    require(tela_w4a4_scratch_bytes(16, 5376, 32, 32) == 0, "w4a4 invalid group_size=32 must return 0");
    require(std::string(tela_w4a4_last_error()).find("group_size") != std::string::npos,
            "expected group_size error message");

    int rc = tela_w4a4_quantize_down(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 256, 32, 256, nullptr);
    require(rc != 0 && std::string(tela_w4a4_last_error()).find("non-null") != std::string::npos,
            "null buffers in quantize_down must fail with descriptive error");

    rc = tela_w4a4_gemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 15, 256, 32, 256, nullptr);
    require(rc != 0 && std::string(tela_w4a4_last_error()).find("divisible by 8") != std::string::npos,
            "non-multiple-of-8 n in gemm must fail with descriptive error");

    int dummy = 0;
    rc = tela_w4a4_linear(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, nullptr, &dummy, &dummy, 16,
                          16, 64, 256, 32, 256, nullptr);
    require(rc != 0 && std::string(tela_w4a4_last_error()).find("scratch_bytes") != std::string::npos,
            "undersized scratch in w4a4 linear must fail with descriptive error");

    rc = tela_w4a4_linear(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                          0, 64, 256, 32, 256, nullptr);
    require(rc == 0 && std::strlen(tela_w4a4_last_error()) == 0, "m=0 w4a4 linear must succeed and clear last_error");

    const std::size_t a8_256 = tela_w4a8_scratch_bytes(4096, 5376, 32, 256);
    const std::size_t e8_256 = linear::w4a8::coded_bytes(linear::Input::plain, 4096, 5376, 32, 256);
    require(a8_256 == e8_256 && a8_256 > s256, "w4a8 scratch_bytes mismatch for g=256/r=32");
    require(std::strlen(tela_w4a4_last_error()) == 0, "last_error should be empty after valid w4a8 scratch_bytes");

    const std::size_t a8_128 = tela_w4a8_scratch_bytes(4096, 5376, 64, 128);
    const std::size_t e8_128 = linear::w4a8::coded_bytes(linear::Input::plain, 4096, 5376, 64, 128);
    require(a8_128 == e8_128 && a8_128 > s128, "w4a8 scratch_bytes mismatch for g=128/r=64");
    require(tela_w4a8_scratch_bytes(0, 5376, 32, 256) == 0, "w4a8 m=0 scratch_bytes must be 0");

    require(tela_w4a8_scratch_bytes(16, 5376, 32, 32) == 0, "w4a8 invalid group_size=32 must return 0");
    require(std::string(tela_w4a4_last_error()).find("group_size") != std::string::npos,
            "expected w4a8 group_size error message");

    rc = tela_w4a8_linear(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, nullptr, &dummy, &dummy, 16,
                          16, 64, 256, 32, 256, nullptr);
    require(rc != 0 && std::string(tela_w4a4_last_error()).find("scratch_bytes") != std::string::npos,
            "undersized scratch in w4a8 linear must fail with descriptive error");

    rc = tela_w4a8_linear(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, nullptr, &dummy, &dummy, a8_256,
                          16, 15, 256, 32, 256, nullptr);
    require(rc != 0 && std::string(tela_w4a4_last_error()).find("divisible by 8") != std::string::npos,
            "non-multiple-of-8 n in w4a8 linear must fail with descriptive error");

    rc = tela_w4a8_linear(nullptr, &dummy, &dummy, &dummy, &dummy, &dummy, nullptr, &dummy, &dummy, a8_256,
                          16, 64, 256, 32, 256, nullptr);
    require(rc != 0 && std::string(tela_w4a4_last_error()).find("null") != std::string::npos,
            "null buffer in w4a8 linear must fail with descriptive error");

    rc = tela_w4a8_linear(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                          0, 64, 256, 32, 256, nullptr);
    require(rc == 0 && std::strlen(tela_w4a4_last_error()) == 0, "m=0 w4a8 linear must succeed and clear last_error");
  });
}
