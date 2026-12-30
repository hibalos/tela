#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/common/blob_store.h"
#include "models/common/resample.h"
#include "models/h3/audio_vae.h"
#include "models/common/quant_meta.h"
#include "models/h3/refmod.h"
#include "serve/http.h"
#include "serve/multipart.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;

fs::path corpus_root() {
  const fs::path dir(TELA_FUZZ_CORPUS_DIR);
  require(fs::is_directory(dir), "missing fuzz corpus dir: " + dir.string());
  return dir;
}

std::vector<fs::path> list_seeds(const fs::path& dir) {
  require(fs::is_directory(dir), "missing fuzz corpus subdir: " + dir.string());
  std::vector<fs::path> out;
  for (const auto& entry : fs::directory_iterator(dir))
    if (entry.is_regular_file()) out.push_back(entry.path());
  std::sort(out.begin(), out.end());
  require(!out.empty(), "empty fuzz corpus subdir: " + dir.string());
  return out;
}

std::string read_all_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  require(bool(in), "failed to open seed: " + p.string());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void fuzz_safetensors_corpus(const fs::path& dir) {
  const auto seeds = list_seeds(dir);
  for (const fs::path& seed : seeds) {
    const std::string err = check::error_of([&] {
      const Safetensors st(seed);
      for (const std::string& name : st.names()) (void)st.at(name);
    });
    require(!err.empty(), "corrupt safetensors seed must throw cleanly: " + seed.filename().string());
  }
  std::printf("PASS fuzz_corpus safetensors: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_resample_corpus(const fs::path& dir) {
  const auto seeds = list_seeds(dir);
  for (const fs::path& seed : seeds) {
    std::istringstream iss(read_all_bytes(seed));
    int in_rate = 0, out_rate = 0, in_ch = 0, out_ch = 0, count = 0, expect_ok = 0;
    require(bool(iss >> in_rate >> out_rate >> in_ch >> out_ch >> count >> expect_ok),
            "bad resample seed format: " + seed.string());
    std::vector<float> pcm(std::size_t(std::max(1, count)) * std::size_t(std::max(1, in_ch)), 0.0f);
    if (count > 0 && in_ch > 0 && in_rate > 0) {
      for (int i = 0; i < count; ++i) {
        const float v = std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * float(i) / float(in_rate));
        for (int c = 0; c < in_ch; ++c) pcm[std::size_t(i) * std::size_t(in_ch) + std::size_t(c)] = v;
      }
    }
    if (expect_ok) {
      const media::ResampledAudio r =
          media::resample_polyphase(pcm.data(), count, in_ch, in_rate, out_ch, out_rate);
      require(r.count > 0 && r.channels == out_ch && r.rate == out_rate &&
                  r.samples.size() == std::size_t(out_ch) * std::size_t(r.count),
              "valid coprime resample returned invalid shape: " + seed.filename().string());
      for (float v : r.samples) require(std::isfinite(v) && std::abs(v) <= 2.5f, "resample output out of range");
      if (out_rate == audio_vae::k_sample_rate && in_ch <= 2) {
        const audio_vae::Wave w = audio_vae::resample(pcm.data(), count, in_ch, in_rate);
        require(w.count == r.count, "audio_vae::resample wrapper mismatch");
      }
    } else {
      const std::string err = check::error_of([&] {
        (void)media::resample_polyphase(pcm.data(), count, in_ch, in_rate, out_ch, out_rate);
      });
      require(!err.empty(), "invalid/overflow resample seed must throw cleanly: " + seed.filename().string());
    }
  }
  std::printf("PASS fuzz_corpus resample: %zu seeds replayed cleanly (incl. 192001 Hz coprime & int-overflow guard)\n",
              seeds.size());
}

void fuzz_tokenizer_corpus(const fs::path& dir) {
  const auto seeds = list_seeds(dir);
  for (const fs::path& seed : seeds) {
    const std::string raw = read_all_bytes(seed);
    if (seed.filename().string().starts_with("valid_")) {
      const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(raw);
      const std::vector<std::string> valid_adversarial = {
          "",
          std::string("\x00\x01\x02", 3),
          "   a  b  \xC3\xA9 \xF0\x9F\x98\x80",
          "<bos>a<eos>",
          std::string(4096, ' '),
      };
      for (const std::string& input : valid_adversarial) {
        const auto ids = tok.encode(input, true);
        require(ids.size() <= input.size() + 8, "tokenizer output blew up unexpectedly");
      }
      const std::vector<std::string> invalid_utf8 = {
          std::string("\x00\x01\x02\xFF\xFE\x80", 6),
          "\xC3",
      };
      for (const std::string& bad : invalid_utf8) {
        const std::string err = check::error_of([&] { (void)tok.encode(bad, true); });
        require(!err.empty(), "tokenizer must reject invalid UTF-8 cleanly");
      }
    } else {
      const std::string err = check::error_of([&] {
        const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(raw);
        (void)tok.encode("hello", true);
      });
      require(!err.empty(), "corrupt tokenizer seed must throw cleanly: " + seed.filename().string());
    }
  }
  std::printf("PASS fuzz_corpus tokenizer: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_http_and_multipart_corpus(const fs::path& http_dir, const fs::path& mp_dir) {
  const auto http_seeds = list_seeds(http_dir);
  const auto mp_seeds = list_seeds(mp_dir);
  const check::ScratchDir tmp("fuzz_http_serve");
  std::atomic<int> backend_calls{0};

  serve::RenderBackend backend;
  backend.default_model = "h3-fuzz";
  backend.render = [&](const cli::RenderSpec&, const serve::RenderContext&) -> cli::RenderResult {
    backend_calls.fetch_add(1, std::memory_order_relaxed);
    throw std::runtime_error("fuzz seed must never trigger render");
  };
  serve::ServerOptions opts;
  opts.work_dir = tmp.dir / "work";
  serve::Server server(std::move(backend), std::move(opts));
  server.start();
  const int port = server.port();

  for (const fs::path& seed : http_seeds) {
    const std::string bytes = read_all_bytes(seed);
    if (seed.extension() == ".json") {
      const auto r = tela::serve_test::post(port, "/v1/images/generations", bytes);
      require(r.status == 400, "malformed JSON seed must return 400: " + seed.filename().string());
    } else {
      (void)seppia::serve::parse_http_request_head(bytes, 64u << 10, 1u << 20);
      const std::string raw_resp = tela::serve_test::raw_exchange(port, bytes, true, 3000);
      if (!raw_resp.empty()) {
        const auto parsed = tela::serve_test::parse_response_head(raw_resp);
        require(parsed.status == 400 || parsed.status == 411 || parsed.status == 413,
                "HTTP fuzz seed returned unexpected status " + std::to_string(parsed.status) + ": " +
                    seed.filename().string());
      }
    }
  }

  for (const fs::path& seed : mp_seeds) {
    const std::string bytes = read_all_bytes(seed);
    const std::size_t sep = bytes.find("\r\n\r\n");
    require(sep != std::string::npos, "multipart seed missing header/body split: " + seed.filename().string());
    const std::string ct = bytes.substr(0, sep);
    const std::string body = bytes.substr(sep + 4);
    const bool expect_ok = seed.filename().string().starts_with("valid_");

    const serve::MultipartResult pure = serve::MultipartForm::parse(ct, body);
    require(pure.ok == expect_ok,
            "pure-CPU multipart seed mismatch for " + seed.filename().string() + ": " + pure.error);

    const std::string wire =
        "POST /v1/images/edits HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: " + ct +
        "\r\nContent-Length: " + std::to_string(body.size()) +
        "\r\nConnection: close\r\n\r\n" + body;
    const std::string raw_mp = tela::serve_test::raw_exchange(port, wire, true, 3000);
    if (!expect_ok && !raw_mp.empty()) {
      const auto parsed = tela::serve_test::parse_response_head(raw_mp);
      require(parsed.status == 400 || parsed.status == 413,
              "malformed multipart seed must fail closed on live socket: " + seed.filename().string());
    }
  }

  require(backend_calls.load(std::memory_order_relaxed) == 0,
          "HTTP & multipart fuzz seeds must never invoke render backend");
  const auto health = tela::serve_test::get(port, "/health");
  require(health.status == 200, "HTTP server must stay healthy after all malformed fuzz seeds");
  server.stop();
  std::printf("PASS fuzz_corpus http+multipart: %zu http + %zu multipart seeds replayed cleanly\n",
              http_seeds.size(), mp_seeds.size());
}

void fuzz_refmod_and_blob_corpus(const fs::path& dir) {
  const auto seeds = list_seeds(dir);
  const check::ScratchDir tmp("fuzz_blob_store");
  BlobStore store(tmp.dir, 1u);

  for (const fs::path& seed : seeds) {
    if (seed.extension() == ".blob") {
      const std::string key = "deadbeef00000001";
      const fs::path dst = store.entry_path(key);
      fs::copy_file(seed, dst, fs::copy_options::overwrite_existing);
      std::vector<std::byte> out;
      const bool ok = store.load(key, out);
      require(!ok && out.empty(), "corrupt blob seed must fail closed: " + seed.filename().string());
    } else {
      const std::string err = check::error_of([&] { (void)refmod::load(seed); });
      require(!err.empty(), "corrupt refmod seed must throw cleanly: " + seed.filename().string());
    }
  }
  std::printf("PASS fuzz_corpus refmod_blob: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_comfy_quant_corpus(const fs::path& dir) {
  const auto seeds = list_seeds(dir);
  const check::ScratchDir tmp("fuzz_comfy_quant");
  for (const fs::path& seed : seeds) {
    const std::string raw = read_all_bytes(seed);
    std::vector<std::byte> bytes(raw.size());
    std::memcpy(bytes.data(), raw.data(), raw.size());
    const fs::path st_path = tmp.dir / (seed.stem().string() + ".safetensors");
    const std::vector<std::pair<std::string, TensorView>> views = {
        {"layer.comfy_quant", TensorView{Dtype::u8, {static_cast<std::int64_t>(bytes.size())}, bytes.data(), bytes.size()}},
    };
    write_safetensors(st_path, views);
    const Safetensors st(st_path);
    const std::string err = check::error_of([&] { (void)quant::parse_comfy_quant(st, "layer"); });
    require(!err.empty(), "corrupt comfy_quant seed must fail closed: " + seed.filename().string());
  }
  std::printf("PASS fuzz_corpus comfy_quant: %zu seeds replayed cleanly\n", seeds.size());
}

}  // namespace

int main() {
  return check::run("fuzz_corpus_replay", [] {
    const fs::path root = corpus_root();
    fuzz_safetensors_corpus(root / "safetensors");
    fuzz_resample_corpus(root / "resample");
    fuzz_tokenizer_corpus(root / "tokenizer");
    fuzz_http_and_multipart_corpus(root / "http", root / "multipart");
    fuzz_refmod_and_blob_corpus(root / "refmod_blob");
    fuzz_comfy_quant_corpus(root / "comfy_quant");
  });
}
