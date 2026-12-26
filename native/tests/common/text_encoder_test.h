#pragma once

#include "common/bf16_support.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace te_test {

inline const char* const cases[] = {"crush-05mp", "crush-092mp"};

inline std::filesystem::path checkpoint() {
  if (const std::string path = tela::os::env_var("H3_TE_CHECKPOINT"); !path.empty()) {
    if (std::filesystem::exists(path)) return path;
    throw check::Skip{"no text encoder checkpoint at " + path};
  }
  return check::model("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
}

inline double bar(const std::string& name, const std::string& test, const std::string& group) {
  std::ifstream file(check::repo("results/R3-TE/reference-errors.json"));
  if (!file) throw check::Skip{"no results/R3-TE/reference-errors.json (te-4)"};
  return nlohmann::json::parse(file).at(name).at(test).at(group).get<double>();
}

struct Distance {
  double all = 0, vision = 0, text = 0;
};

template <class A, class B>
Distance rel_l2(const std::vector<A>& got, const std::vector<B>& want, const std::vector<std::uint8_t>& is_vision, int width) {
  double d[3] = {}, n[3] = {};
  for (std::size_t r = 0; r < is_vision.size(); ++r)
    for (int c = 0; c < width; ++c) {
      const std::size_t i = r * width + c;
      const double a = float(got[i]), b = float(want[i]), e = (a - b) * (a - b), w = b * b;
      d[0] += e, n[0] += w;
      d[is_vision[r] ? 1 : 2] += e, n[is_vision[r] ? 1 : 2] += w;
    }
  return {std::sqrt(d[0] / n[0]), std::sqrt(d[1] / n[1]), std::sqrt(d[2] / n[2])};
}

}  // namespace te_test
