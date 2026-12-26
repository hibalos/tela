#include "common/test_support.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/perf.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using check::require;
namespace perf = tela::perf;

bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

void test_reset_and_defaults() {
  perf::State st;
  require(st.cuda_graph_summary() == "N/A", "fresh cuda_graph must be N/A");
  require(st.pdl_summary() == "N/A", "fresh pdl must be N/A");
  require(st.format_warnings().empty(), "fresh state must have zero warnings");

  st.record_fusion("qkv_chunk", true);
  st.record_graph_capture(412);
  st.record_graph_replay(412);
  st.pdl.record_launch(250);
  st.record_text_eviction();
  st.record_text_eviction();
  st.record_heap_park("vram_cap");
  st.set_field("ref_cache", "ON(steps=1..5,ref=33%)");
  st.set_field("vram_plan", "resident=50/50");
  st.note("test_tag", "test_reason");

  st.reset();
  const perf::Snapshot snap = st.snapshot();
  require(st.cuda_graph_summary() == "N/A", "reset must clear cuda_graph");
  require(snap.graph.captures == 0 && snap.graph.replays == 0 && snap.graph.nodes == 0,
          "reset must zero cuda_graph counters");
  require(st.pdl_summary() == "N/A" && snap.pdl_launches == 0, "reset must clear pdl");
  require(snap.fusions.empty() && snap.fields.empty() && snap.notes.empty(), "reset must clear fusions, fields, notes");
  require(snap.text_evictions == 0 && snap.heap_parks == 0 && snap.heap_park_reason == nullptr,
          "reset must clear evictions and heap parks");
  require(st.format_warnings().empty(), "reset must clear all warnings");
}

void test_run_scope_isolation_and_unwind() {
  perf::state().reset();
  perf::state().record_fusion("qkv_chunk", false, perf::k_off_fallback);
  perf::state().note("stale_note", "must_be_cleared");
  {
    perf::RunScope scope;
    require(perf::state().snapshot().fusions.empty() && perf::state().snapshot().notes.empty(),
            "RunScope entry must reset stale perf state");
    perf::state().record_graph_capture(200);
    perf::state().note("inner_note", "active");
    require(perf::state().snapshot().note_count("inner_note") == 1, "inner state visible inside RunScope");
  }
  require(perf::state().snapshot().notes.empty() && perf::state().cuda_graph_summary() == "N/A",
          "RunScope exit must clean up perf state");

  bool caught = false;
  try {
    perf::RunScope scope;
    perf::state().record_heap_park("oom_before_throw");
    perf::state().note("failed_run_note", "exploded");
    throw std::runtime_error("simulated render failure");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "simulated exception must propagate");
  require(perf::state().snapshot().heap_parks == 0 && perf::state().snapshot().notes.empty(),
          "RunScope must reset perf state on exception unwind");
}

void test_cuda_graph_formatting_and_warnings() {
  perf::State st;
  st.record_graph_capture(412);
  require(st.cuda_graph_summary() == "ON(nodes=412,replays=1)",
          "capture-only 2-step run must report ON(nodes=412,replays=1), got " + st.cuda_graph_summary());
  require(st.format_warnings().empty(), "capture-only run must not warn");

  for (int i = 0; i < 4; ++i) st.record_graph_replay(412);
  require(st.cuda_graph_summary() == "ON(nodes=412,replays=5)",
          "1 capture + 4 replays must report replays=5, got " + st.cuda_graph_summary());
  require(st.format_warnings().empty(), "active cuda_graph must not warn");

  st.reset();
  st.record_graph_replay(320);
  st.record_graph_replay(320);
  require(st.cuda_graph_summary() == "ON(nodes=320,replays=2)",
          "warm replay without capture must report nodes and replays, got " + st.cuda_graph_summary());

  st.reset();
  st.record_graph_off(perf::OffReason{"partial_step", false});
  st.record_graph_replay(128);
  require(st.cuda_graph_summary() == "ON(nodes=128,replays=1,partial=partial_step)",
          "partial graph replay summary mismatch: " + st.cuda_graph_summary());
  require(st.format_warnings().empty(), "non-warn partial reason must not warn");

  st.reset();
  st.record_graph_replay(256);
  st.record_graph_off(perf::k_off_capture_failed);
  require(st.cuda_graph_summary() == "ON(nodes=256,replays=1,partial=capture_failed)",
          "warn partial graph replay summary mismatch: " + st.cuda_graph_summary());
  {
    const std::string warns = st.format_warnings();
    require(contains(warns, "cuda_graph=ON(partial=capture_failed)"),
            "partial replay warning mismatch: '" + warns + "'");
    require(!contains(warns, "cuda_graph=OFF("), "partial replay warning must not contradict ON with OFF");
  }

  for (perf::OffReason expected_off :
       {perf::k_off_user, perf::k_off_not_applicable, perf::k_off_single_step, perf::k_off_gpu_limit,
        perf::k_off_short_run}) {
    st.reset();
    st.record_graph_off(expected_off);
    require(st.cuda_graph_summary() == std::string("OFF(") + expected_off.label + ")",
            std::string("cuda_graph expected off mismatch: ") + st.cuda_graph_summary());
    require(st.format_warnings().empty(),
            std::string("cuda_graph=OFF(") + expected_off.label + ") must not warn, got " + st.format_warnings());
  }

  for (perf::OffReason unexpected_off :
       {perf::k_off_capture_failed, perf::k_off_low_vram, perf::k_off_streamed_blocks, perf::k_off_dynamic_layout,
        perf::k_off_default_stream, perf::k_off_no_staging}) {
    st.reset();
    st.record_graph_off(unexpected_off);
    const std::string want = std::string("cuda_graph=OFF(") + unexpected_off.label + ")";
    require(st.cuda_graph_summary() == std::string("OFF(") + unexpected_off.label + ")",
            "unexpected off summary mismatch: " + st.cuda_graph_summary());
    require(contains(st.format_warnings(), want),
            "expected warning '" + want + "', got '" + st.format_warnings() + "'");
  }

  st.reset();
  st.record_graph_off(perf::k_off_user);
  require(st.format_warnings().empty(), "initial user off must not warn");
  st.record_graph_off(perf::k_off_capture_failed);
  require(contains(st.format_warnings(), "cuda_graph=OFF(capture_failed)"),
          "warn off must upgrade prior non-warn reason");
}

void test_pdl_formatting_and_finalize() {
  perf::State st;
  st.pdl.record_launch(100);
  st.pdl.record_launch(150);
  require(st.pdl_summary() == "ON(launches=250)", "expected ON(launches=250), got " + st.pdl_summary());
  require(st.format_warnings().empty(), "active pdl must not warn");

  st.reset();
  st.finalize_pdl(89);
  require(st.pdl_summary() == "OFF(sm<90)", "cc=89 finalize_pdl must report OFF(sm<90), got " + st.pdl_summary());
  require(st.format_warnings().empty(), "pdl=OFF(sm<90) must not warn");

  st.reset();
  st.finalize_pdl(120);
  require(st.pdl_summary() == "OFF(not_applicable)",
          "cc=120 with 0 launches must report OFF(not_applicable), got " + st.pdl_summary());
  require(st.format_warnings().empty(), "pdl=OFF(not_applicable) must not warn");

  st.reset();
  st.pdl.force_off.store(true);
  st.finalize_pdl(120);
  require(st.pdl_summary() == "OFF(user)", "force_off finalize_pdl must report OFF(user), got " + st.pdl_summary());
  require(st.format_warnings().empty(), "pdl=OFF(user) must not warn");
  st.pdl.force_off.store(false);
  st.pdl.record_launch(12);
  require(st.pdl_summary() == "ON(launches=12)", "recorded launches must take precedence over prior off");
  require(st.format_warnings().empty(), "active pdl launches must suppress pdl=OFF warning");
}

void test_summary_no_na_spam_and_emit() {
  perf::State st;
  st.record_graph_off(perf::k_off_single_step);
  st.finalize_pdl(89);
  const std::string minimal = st.format_summary({
      .streamed_blocks = 0,
      .total_blocks = 24,
      .cc = 89,
      .enc_ms = 10.0,
      .dit_ms = 350.0,
      .vae_ms = 190.0,
      .total_ms = 1370.0,
      .load_ms = 820.0,
      .peak_vram_bytes = std::size_t(6) << 30,
  });
  require(!contains(minimal, "N/A"), "minimal upscaler summary must contain zero N/A spam: " + minimal);
  require(!contains(minimal, "l2_pin"), "dead l2_pin must never appear: " + minimal);
  require(contains(minimal, "load=0.82s"), "load_ms >= 5ms must emit load=: " + minimal);
  require(contains(minimal, "enc=0.01s dit=0.35s vae=0.19s total=1.37s"), "timings mismatch: " + minimal);
  require(contains(minimal, "peak_vram=6.00GiB"), "peak_vram mismatch: " + minimal);

  st.reset();
  st.record_fusion("qkv_chunk", false, perf::OffReason{"rows<=32k", false});
  st.record_fusion("quant_norm", true);
  st.record_fusion("attn_gate", true);
  st.record_fusion("swiglu_quant", true);
  st.record_fusion("mlp_gate", true);
  st.record_graph_capture(412);
  for (int i = 0; i < 4; ++i) st.record_graph_replay(412);
  st.pdl.record_launch(250);
  st.set_field("vram_plan", "resident=50/50");
  {
    tela::gpu::DutyScope duty(70);
    const std::string line = st.format_summary({
        .streamed_blocks = 0,
        .total_blocks = 50,
        .cc = 120,
        .enc_ms = 1420.0,
        .dit_ms = 850.0,
        .vae_ms = 210.0,
        .total_ms = 2550.0,
    });
    const std::string expected =
        "[tela:perf] qkv_chunk=OFF(rows<=32k) quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON "
        "cuda_graph=ON(nodes=412,replays=5) pdl=ON(launches=250) streamed_blocks=0/50 gpu_limit=70% "
        "enc=1.42s dit=0.85s vae=0.21s total=2.55s vram_plan=resident=50/50";
    require(line == expected, "summary line mismatch:\n  got:  " + line + "\n  want: " + expected);
  }
  require(st.format_warnings().empty(), "healthy summary must emit zero warnings");

  std::vector<std::string> emitted;
  {
    tela::ScopedLogSink sink([&](tela::LogLevel level, std::string_view, std::string_view msg) {
      if (level == tela::LogLevel::notice) emitted.emplace_back(msg);
    });
    st.reset();
    st.record_graph_off(perf::k_off_streamed_blocks);
    st.record_text_eviction();
    st.record_heap_park("dwd_vram");
    st.emit({.streamed_blocks = 2, .total_blocks = 50, .cc = 89, .enc_ms = 100.0, .dit_ms = 200.0, .vae_ms = 50.0,
             .total_ms = 350.0});
  }
  require(emitted.size() == 2, "emit with warnings must produce 2 notice lines");
  require(contains(emitted[0], "[tela:perf] ") && contains(emitted[0], "pdl=OFF(sm<90)"),
          "emit must auto-finalize pdl for cc<90: " + emitted[0]);
  require(contains(emitted[1], "[tela:perf:warn] ") && contains(emitted[1], "cuda_graph=OFF(streamed_blocks)") &&
              contains(emitted[1], "text_evictions=1") && contains(emitted[1], "heap_parks=1 (dwd_vram)"),
          "emit warning line mismatch: " + emitted[1]);
}

}

int main() {
  test_reset_and_defaults();
  test_run_scope_isolation_and_unwind();
  test_cuda_graph_formatting_and_warnings();
  test_pdl_formatting_and_finalize();
  test_summary_no_na_spam_and_emit();
  return 0;
}
