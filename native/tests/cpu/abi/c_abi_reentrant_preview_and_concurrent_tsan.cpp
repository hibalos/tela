#include "common/test_support.h"
#include "engine/engine_internal.h"
#include "engine/media.h"
#include "models/h3/codecopsd.h"
#include "tela/engine.h"

#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using check::require;
using namespace tela;

class FakePreviewPipeline final : public engine::Pipeline {
 public:
  explicit FakePreviewPipeline(bool allow_throw = false) : allow_throw_(allow_throw) {
    preview_buf_.assign(std::size_t(2) * 8 * 8 * 3, 0x5Au);
  }

  engine::ModelSpec spec() const override {
    engine::ModelSpec s{};
    s.family = "fake";
    s.default_fps = 24.f;
    s.latent_channels = 16;
    return s;
  }

  engine::RenderMeta meta() const override { return {"fake", "fake_model", "bf16"}; }

  void configure(const engine::Options&, const gpu::Profile&, cudaStream_t, tela_progress_fn, void*) override {}

  engine::RenderResult render(const tela_inputs& in, cudaStream_t, tela_progress_fn fn, void* ctx) override {
    const std::uint64_t call_id = calls_.fetch_add(1, std::memory_order_relaxed);
    if (allow_throw_ && (call_id % 2 == 1)) {
      throw std::runtime_error(std::string(140, static_cast<char>('A' + (call_id % 26))) + "_render_err_" +
                               std::to_string(call_id));
    }
    const std::vector<engine::ProgressBand> bands =
        engine::compute_progress_bands(std::array<double, 2>{1.0, 1.0});
    engine::ScopedProgressBand b0(tracker_, bands[0]);
    {
      std::lock_guard<std::mutex> lk(preview_mu_);
      preview_view_ = {preview_buf_.data(), 2, 8, 8, 24.f};
    }
    ScopeGuard clear_preview([&] {
      std::lock_guard<std::mutex> lk(preview_mu_);
      preview_view_ = {};
    });

    if (fn) {
      tela_progress_event ev{};
      ev.stage = TELA_STAGE_STEP_X0;
      ev.step = 0;
      ev.steps = 2;
      ev.width = 8;
      ev.height = 8;
      ev.frames = 2;
      fn(ctx, &ev);
    }

    if (cancel_ && cancel_->load(std::memory_order_acquire)) {
      observed_cancel_.store(true, std::memory_order_release);
    }

    engine::RenderResult res{};
    res.width = in.width > 0 ? in.width : 8;
    res.height = in.height > 0 ? in.height : 8;
    res.frame_count = 1;
    res.fps = 24.f;
    res.frames.assign(std::size_t(res.width) * res.height * 3, 0x11u);
    return res;
  }

  void free_vram(cudaStream_t) override {
    std::lock_guard<std::mutex> lk(preview_mu_);
    preview_view_ = {};
  }

  void release_vram(cudaStream_t) noexcept override {}

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_ = flag; }
  void set_progress_tracker(engine::ProgressBandTracker* tracker) noexcept override { tracker_ = tracker; }

  engine::PreviewFramesView preview_frames() const noexcept override {
    std::lock_guard<std::mutex> lk(preview_mu_);
    return preview_view_;
  }

  bool observed_cancel() const noexcept { return observed_cancel_.load(std::memory_order_acquire); }

 private:
  bool allow_throw_ = false;
  std::atomic<std::uint64_t> calls_{0};
  std::atomic<bool> observed_cancel_{false};
  const std::atomic<bool>* cancel_ = nullptr;
  engine::ProgressBandTracker* tracker_ = nullptr;
  std::vector<std::uint8_t> preview_buf_;
  mutable std::mutex preview_mu_;
  engine::PreviewFramesView preview_view_{};
};

tela_engine* make_fake_engine(std::shared_ptr<FakePreviewPipeline> pipe) {
  auto* eng = new tela_engine();
  eng->pipeline = std::move(pipe);
  eng->is_ready = true;
  eng->cached_preview = engine::PreviewMode::on;
  eng->last_spec = {24.f, 16, 0, 0, 0, "fake"};
  return eng;
}

void test_reentrant_progress_callback_no_deadlock() {
  auto pipe = std::make_shared<FakePreviewPipeline>(false);
  tela_engine* eng = make_fake_engine(pipe);

  struct CallbackState {
    tela_engine* eng = nullptr;
    int calls = 0;
    bool ok = true;
  } st{eng, 0, true};

  auto cb = [](void* raw, const tela_progress_event* ev) {
    auto* s = static_cast<CallbackState*>(raw);
    ++s->calls;
    if (!ev || ev->stage != TELA_STAGE_STEP_X0) {
      s->ok = false;
      return;
    }
    const std::uint8_t* rgb = nullptr;
    int fc = 0, w = 0, h = 0;
    float fps = 0.f;
    const int p_rc = tela_get_preview_frames(s->eng, &rgb, &fc, &w, &h, &fps);
    if (p_rc != 0 || rgb == nullptr || fc != 2 || w != 8 || h != 8 || fps != 24.f) s->ok = false;

    int pi = -1, pc = -1;
    double bs = -1.0, be = -1.0;
    const int b_rc = tela_get_progress_pass(s->eng, &pi, &pc, &bs, &be);
    if (b_rc != 0 || pi != 0 || pc != 2 || bs != 0.0 || be != 0.5) s->ok = false;

    const char* err = tela_error(s->eng);
    if (!err || std::strlen(err) != 0) s->ok = false;

    if (tela_preview_mode(s->eng) != TELA_PREVIEW_ON) s->ok = false;

    tela_output_spec ospec{};
    if (tela_get_output_spec(s->eng, &ospec) != 0 || ospec.fps != 24.f) s->ok = false;

    tela_cancel(s->eng);
  };

  tela_set_progress(eng, +cb, &st);
  tela_inputs in{};
  in.width = 8;
  in.height = 8;
  tela_outputs out{};
  const int rc = tela_render(eng, &in, &out);
  require(rc == 0, std::string("tela_render failed: ") + tela_error(eng));
  require(st.calls == 1 && st.ok, "re-entrant progress callback assertions failed");
  require(pipe->observed_cancel(), "re-entrant tela_cancel must be visible to pipeline");
  require(tela_free_vram(eng) == 0, "tela_free_vram failed");
  tela_close(eng);
}

void test_eight_thread_concurrent_c_abi_tsan() {
  auto pipe = std::make_shared<FakePreviewPipeline>(true);
  tela_engine* eng = make_fake_engine(pipe);

  constexpr int k_threads = 8;
  constexpr int k_iters = 64;
  std::barrier start_gate(k_threads);
  std::atomic<int> failures{0};
  std::mutex fail_mu;
  std::string first_fail;
  auto record_fail = [&](const std::string& msg) {
    failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(fail_mu);
    if (first_fail.empty()) first_fail = msg;
  };

  auto noop_cb = [](void*, const tela_progress_event*) {};

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    threads.emplace_back([&, tid] {
      start_gate.arrive_and_wait();
      for (int it = 0; it < k_iters; ++it) {
        if (tid < 2) {
          tela_set_progress(eng, (it % 2 == 0) ? +noop_cb : nullptr, nullptr);
          tela_inputs in{};
          in.width = 8;
          in.height = 8;
          tela_outputs out{};
          const int rc = tela_render(eng, &in, &out);
          if (rc != 0) {
            const char* err = tela_error(eng);
            if (!err) record_fail("tela_error returned null after failed render");
            else {
              const std::size_t n = std::strlen(err);
              volatile char sink = n > 0 ? err[n - 1] : '\0';
              (void)sink;
            }
          }
          if (it % 8 == 0) (void)tela_free_vram(eng);
        } else {
          const char* err = tela_error(eng);
          if (!err) {
            record_fail("tela_error returned null");
          } else {
            const std::size_t n = std::strlen(err);
            volatile char sink = n > 0 ? err[n - 1] : '\0';
            (void)sink;
          }
          tela_cancel(eng);
          const std::uint8_t* rgb = nullptr;
          int fc = 0, w = 0, h = 0;
          float fps = 0.f;
          if (tela_get_preview_frames(eng, &rgb, &fc, &w, &h, &fps) != 0)
            record_fail("tela_get_preview_frames returned nonzero");
          int pi = 0, pc = 0;
          double bs = 0.0, be = 0.0;
          if (tela_get_progress_pass(eng, &pi, &pc, &bs, &be) != 0)
            record_fail("tela_get_progress_pass returned nonzero");
          tela_output_spec ospec{};
          if (tela_get_output_spec(eng, &ospec) != 0) record_fail("tela_get_output_spec returned nonzero");
          (void)tela_preview_mode(eng);
        }
      }
    });
  }
  for (std::thread& t : threads) t.join();
  tela_close(eng);
  require(failures.load() == 0, "concurrent C ABI test failed: " + first_fail);
}

void test_concurrent_codecopsd_opens() {
  if (!engine::has_codec_gazer() || !engine::find_media_tool("ffmpeg")) return;
  constexpr int k_threads = 4;
  constexpr int k_w = 32;
  constexpr int k_h = 32;
  std::vector<std::uint8_t> rgb(std::size_t(k_w) * k_h * 3, 0u);
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 37u) & 0xFFu);

  std::barrier gate(k_threads);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&] {
      gate.arrive_and_wait();
      try {
        const engine::Gaze g = engine::codec_gaze(rgb.data(), 1, k_h, k_w, std::nullopt, false);
        if (g.kept_count() < 1) failures.fetch_add(1, std::memory_order_relaxed);
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& th : threads) th.join();
  require(failures.load() == 0, "concurrent codec_gaze opens failed");
}

}  // namespace

int main() {
  return check::run("c_abi_reentrant_preview_and_concurrent_tsan", [] {
    test_reentrant_progress_callback_no_deadlock();
    test_eight_thread_concurrent_c_abi_tsan();
    test_concurrent_codecopsd_opens();
  });
}
