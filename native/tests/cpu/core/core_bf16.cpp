#include "common/test_support.h"
#include "core/bf16.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

using check::require;
namespace bf16 = tela::bf16;

float f32_from_bits(std::uint32_t u) noexcept { return std::bit_cast<float>(u); }
std::uint32_t f32_bits(float f) noexcept { return std::bit_cast<std::uint32_t>(f); }

struct PlainBf16 {
  std::uint16_t raw = 0;
};

void test_zeros_and_infinities() {
  require(bf16::from_f32(0.0f) == 0x0000u, "+0.0 -> 0x0000");
  require(bf16::from_f32(-0.0f) == 0x8000u, "-0.0 -> 0x8000");
  require(f32_bits(bf16::to_f32(std::uint16_t{0x0000u})) == 0x00000000u, "0x0000 -> +0.0");
  require(f32_bits(bf16::to_f32(std::uint16_t{0x8000u})) == 0x80000000u, "0x8000 -> -0.0");

  const float pos_inf = std::numeric_limits<float>::infinity();
  require(bf16::from_f32(pos_inf) == 0x7f80u, "+Inf -> 0x7f80");
  require(bf16::from_f32(-pos_inf) == 0xff80u, "-Inf -> 0xff80");
  require(std::isinf(bf16::to_f32(std::uint16_t{0x7f80u})) && !std::signbit(bf16::to_f32(std::uint16_t{0x7f80u})),
          "0x7f80 -> +Inf");
  require(std::isinf(bf16::to_f32(std::uint16_t{0xff80u})) && std::signbit(bf16::to_f32(std::uint16_t{0xff80u})),
          "0xff80 -> -Inf");
}

void test_ties_to_even_and_overflow() {
  require(bf16::from_f32(f32_from_bits(0x3f808000u)) == 0x3f80u, "normal even tie rounds down");
  require(bf16::from_f32(f32_from_bits(0x3f808001u)) == 0x3f81u, "normal above midpoint rounds up");
  require(bf16::from_f32(f32_from_bits(0x3f818000u)) == 0x3f82u, "normal odd tie rounds up");
  require(bf16::from_f32(f32_from_bits(0xbf808000u)) == 0xbf80u, "negative normal even tie rounds toward zero");
  require(bf16::from_f32(f32_from_bits(0xbf818000u)) == 0xbf82u, "negative normal odd tie rounds away from zero");

  require(bf16::from_f32(f32_from_bits(0x00008000u)) == 0x0000u, "subnormal even tie (0) rounds down");
  require(bf16::from_f32(f32_from_bits(0x00008001u)) == 0x0001u, "subnormal above midpoint rounds to min subnormal");
  require(bf16::from_f32(f32_from_bits(0x00018000u)) == 0x0002u, "subnormal odd tie rounds to even");
  require(bf16::from_f32(f32_from_bits(0x007f8000u)) == 0x0080u, "subnormal max odd tie promotes to min normal");

  require(bf16::from_f32(f32_from_bits(0x7f7f7fffu)) == 0x7f7fu, "below max-finite midpoint stays max finite");
  require(bf16::from_f32(f32_from_bits(0x7f7f8000u)) == 0x7f80u, "max-finite odd tie overflows to +Inf");
  require(bf16::from_f32(f32_from_bits(0xff7f8000u)) == 0xff80u, "neg max-finite odd tie overflows to -Inf");
  require(bf16::from_f32(std::numeric_limits<float>::max()) == 0x7f80u, "FLT_MAX overflows to +Inf");
  require(bf16::from_f32(-std::numeric_limits<float>::max()) == 0xff80u, "-FLT_MAX overflows to -Inf");
}

void test_nans_preserve_quiet_and_sign() {
  constexpr std::uint32_t k_nans[] = {
      0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u, 0x7f80ffffu, 0xff80ffffu, 0x7fffffffu, 0xffffffffu,
  };
  for (std::uint32_t bits : k_nans) {
    const std::uint16_t b = bf16::from_f32(f32_from_bits(bits));
    const float back = bf16::to_f32(b);
    require(std::isnan(back), "FP32 NaN must remain NaN after BF16 round-trip");
    require((b & 0x0040u) != 0u, "BF16 NaN must set quiet bit");
    require((b & 0x8000u) == ((bits >> 16) & 0x8000u), "BF16 NaN must preserve sign bit");
  }
}

void test_generic_2byte_overload() {
  const PlainBf16 v = bf16::from_f32<PlainBf16>(-3.5f);
  require(v.raw == 0xc060u, "PlainBf16 from_f32(-3.5f)");
  require(bf16::to_f32(v) == -3.5f, "PlainBf16 to_f32(-3.5f)");
}

}  // namespace

int main() {
  return check::run("core_bf16", [] {
    test_zeros_and_infinities();
    test_ties_to_even_and_overflow();
    test_nans_preserve_quiet_and_sign();
    test_generic_2byte_overload();
  });
}
