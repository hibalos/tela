#include "common/test_support.h"
#include "doctor.h"
#include "engine/options.h"
#include "models/h3/options.h"
#include "render_spec.h"

#include <exception>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace {

using check::require;

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool k_sanitized_build = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr bool k_sanitized_build = true;
#else
constexpr bool k_sanitized_build = false;
#endif
#else
constexpr bool k_sanitized_build = false;
#endif

void exercise_deep_cli_and_options_parsing() {
  const std::vector<std::string_view> raw_pairs = {
      "steps=6",
      "quant=dit=int8",
      "quant=text=int8",
      "spark=on",
      "spark-topk=0.2",
      "vram-budget=20gb",
      "ram-budget=48gb",
      "megapixels=0.75",
      "audio=generate",
      "ref-tokens=codec:0.7",
  };
  const tela::engine::Options eng_opts = tela::engine::parse_with_auto_preset(raw_pairs, {}, false);
  require(eng_opts.vram_budget_bytes == (std::size_t(20) << 30), "stack_headroom: parsed vram budget");

  const tela::model::Options h3_opts = tela::model::parse(raw_pairs);
  require(h3_opts.steps == 6 && h3_opts.attention.variant == tela::plan::Variant::spark,
          "stack_headroom: parsed h3 options");

  tela::cli::RenderSpec spec;
  const nlohmann::json j = {
      {"prompt", "stack headroom test prompt"},
      {"size", "1280x720"},
      {"frames", 22},
      {"seed", 42},
      {"steps", 6},
      {"spark", "on"},
      {"audio", "generate"},
  };
  tela::cli::parse_spec_json(j, spec, tela::cli::SpecPolicy::local_fs);
  tela::cli::validate_spec_geometry(spec);
  tela::cli::preflight_validate_options(spec.options);
  const nlohmann::json roundtrip = tela::cli::spec_to_json(spec);
  require(roundtrip.at("width").get<int>() == 1280 && roundtrip.at("height").get<int>() == 720,
          "stack_headroom: spec JSON roundtrip");

  const tela::cli::DoctorReport doc = tela::cli::collect_doctor_report(0);
  const std::string doc_txt = tela::cli::format_doctor_text(doc, false);
  require(!doc_txt.empty(), "stack_headroom: doctor report formatted");
}

void run_on_1mib_stack() {
  std::exception_ptr err;
#ifdef _WIN32
  std::thread th([&] {
    try {
      exercise_deep_cli_and_options_parsing();
    } catch (...) {
      err = std::current_exception();
    }
  });
  th.join();
#else
  struct State {
    std::exception_ptr err;
  } st;
  pthread_attr_t attr;
  require(::pthread_attr_init(&attr) == 0, "pthread_attr_init");
  const std::size_t stack_bytes = k_sanitized_build ? (std::size_t(2) << 20) : (std::size_t(1) << 20);
  require(::pthread_attr_setstacksize(&attr, stack_bytes) == 0, "pthread_attr_setstacksize(1 MiB)");
  pthread_t tid{};
  auto entry = [](void* raw) -> void* {
    auto* s = static_cast<State*>(raw);
    try {
      exercise_deep_cli_and_options_parsing();
    } catch (...) {
      s->err = std::current_exception();
    }
    return nullptr;
  };
  const int rc = ::pthread_create(&tid, &attr, entry, &st);
  ::pthread_attr_destroy(&attr);
  require(rc == 0, "pthread_create with 1 MiB stack");
  require(::pthread_join(tid, nullptr) == 0, "pthread_join");
  err = st.err;
#endif
  if (err) std::rethrow_exception(err);
}

}  // namespace

int main() {
  return check::run("stack_headroom", [] {
    run_on_1mib_stack();
  });
}
