#include "core/checked.h"

typedef unsigned __int128 Wide;

int main() {
  static_assert(sizeof(std::size_t) == 8, "requires a 64-bit target");
  static_assert(sizeof(Wide) == 16, "requires a 128-bit reference");
  std::size_t a, b, c, d, e;
  __CPROVER_havoc_object(&a);
  __CPROVER_havoc_object(&b);
  __CPROVER_havoc_object(&c);
  __CPROVER_havoc_object(&d);
  __CPROVER_havoc_object(&e);

  const Wide max_size = static_cast<std::size_t>(-1);
  const Wide sum = static_cast<Wide>(a) + b;
  __CPROVER_assert(tela::vram::sat_add(a, b) == (sum > max_size ? max_size : sum),
                   "sum saturates only on overflow");
  __CPROVER_assert(tela::vram::sat_sub(a, b) == (a >= b ? a - b : static_cast<std::size_t>(0)),
                   "subtraction cannot wrap");

  __CPROVER_assert(tela::vram::fits(e, 0, 0, 0, 0), "empty allocation always fits");
  const bool tail_fits = a <= e && tela::vram::fits(e - a, b, c, d, 0);
  __CPROVER_assert(tela::vram::fits(e, a, b, c, d) == tail_fits,
                   "admission is equivalent to removing one affordable charge");
  __CPROVER_assert((a <= e && b <= e - a) == (sum <= e),
                   "one affordable charge preserves exact remaining capacity");

  const Wide usable = tela::vram::usable_with_floor(a, b, c, d);
  const Wide cost = static_cast<Wide>(e) + d;
  const bool admissible = cost + b <= a && (c == 0 || cost <= c);
  __CPROVER_assert(e == 0 || (e <= usable) == admissible,
                   "floor and budget cap admit exactly the positive affordable requests");

  const Wide after_owned = tela::vram::usable_with_floor(a, b, c, 0, d);
  const bool admissible_owned = static_cast<Wide>(e) + b <= a && (c == 0 || cost <= c);
  __CPROVER_assert(e == 0 || (e <= after_owned) == admissible_owned,
                   "owned bytes constrain only the cap and never increase physical free");
}
