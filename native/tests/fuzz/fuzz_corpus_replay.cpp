#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/common/blob_store.h"
#include "models/common/resample.h"
#include "models/h3/audio_vae.h"
#include "models/h3/refmod.h"
#include "serve.h"
#include "text/tokenizer.h"

#include <httplib.h>

#include <algorithm>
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
    if (seed.filename().string().starts_with("valid_")) {
      const text::Tokenizer tok(seed);
      const std::vector<std::string> adversarial = {
          "",
          std::string("\x00\x01\x02\xFF\xFE\x80", 6),
          "   a  b  \xC3\xA9 \xF0\x9F\x98\x80",
          "\xC3",  // truncated UTF-8 lead byte
          "<bos>a<eos>",
          std::string(4096, ' '),
      };
      for (const std::string& input : adversarial) {
        const auto ids = tok.encode(input, 256);
        require(ids.size() <= 256, "tokenizer exceeded max_tokens");
      }
    } else {
      const std::string err = check::error_of([&] {
        const text::Tokenizer tok(seed);
        (void)tok.encode("hello");
      });
      require(!err.empty(), "corrupt tokenizer seed must throw cleanly: " + seed.filename().string());
    }
  }
  std::printf("PASS fuzz_corpus tokenizer: %zu seeds replayed cleanly\n", seeds.size());
}

void raw_send_and_drain(int port, std::string_view raw) {
  httplib::Error conn_err = httplib::Error::Success;
  const auto fd = httplib::detail::create_client_socket(
      "127.0.0.1", "", port, AF_INET, false, false, nullptr, 3, 0, 3, 0, 3, 0, "", conn_err);
  require(fd != INVALID_SOCKET, "raw fuzz TCP connect failed");
  struct CloseGuard {
    socket_t s;
    ~CloseGuard() noexcept { httplib::detail::close_socket(s); }
  } guard{fd};
  std::size_t off = 0;
  while (off < raw.size()) {
    const auto n = ::send(fd, raw.data() + off, static_cast<int>(raw.size() - off), 0);
    if (n <= 0) break;
    off += static_cast<std::size_t>(n);
  }
  char buf[1024];
  while (::recv(fd, buf, static_cast<int>(sizeof(buf)), 0) > 0) {}
}

void fuzz_http_corpus(const fs::path& dir) {
  const auto seeds = list_seeds(dir);
  const check::ScratchDir tmp("fuzz_http_serve");
  cli::RenderBackend backend;
  backend.default_model = "h3-fuzz";
  backend.work_dir = tmp.dir / "work";
  backend.render = [](const cli::RenderSpec&, const cli::ProgressFn&) -> cli::RenderResult {
    throw std::runtime_error("fuzz seed must never trigger render");
  };
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client client("127.0.0.1", server.port());

  for (const fs::path& seed : seeds) {
    const std::string bytes = read_all_bytes(seed);
    if (seed.extension() == ".json") {
      const auto r = client.Post("/v1/images/generations", bytes, "application/json");
      require(r && r->status == 400, "malformed JSON seed must return 400: " + seed.filename().string());
    } else {
      raw_send_and_drain(server.port(), bytes);
    }
  }
  const auto health = client.Get("/health");
  require(health && health->status == 200, "HTTP server must stay healthy after all malformed fuzz seeds");
  server.stop();
  std::printf("PASS fuzz_corpus http: %zu seeds replayed cleanly\n", seeds.size());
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

}  // namespace

int main() {
  return check::run("fuzz_corpus_replay", [] {
    const fs::path root = corpus_root();
    fuzz_safetensors_corpus(root / "safetensors");
    fuzz_resample_corpus(root / "resample");
    fuzz_tokenizer_corpus(root / "tokenizer");
    fuzz_http_corpus(root / "http");
    fuzz_refmod_and_blob_corpus(root / "refmod_blob");
  });
}
