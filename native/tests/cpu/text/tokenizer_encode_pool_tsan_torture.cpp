#include "common/test_support.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using check::require;
using tela::text::EncodeOptions;
using tela::text::EncodePool;
using tela::text::Tokenizer;

namespace {

std::string build_gemma_json() {
  nlohmann::json vocab = nlohmann::json::object();
  vocab["<pad>"] = 0;
  vocab["<eos>"] = 1;
  vocab["<bos>"] = 2;
  vocab["<unk>"] = 3;
  char hex_buf[8];
  for (int b = 0; b < 256; ++b) {
    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
    vocab[std::string(hex_buf)] = 10 + b;
  }
  vocab["\n"] = 300;
  vocab["\xE2\x96\x81"] = 310;
  vocab["\xE2\x96\x81\xE2\x96\x81"] = 311;
  vocab["h"] = 320;
  vocab["e"] = 321;
  vocab["l"] = 322;
  vocab["o"] = 323;
  vocab["w"] = 324;
  vocab["r"] = 325;
  vocab["d"] = 326;
  vocab["he"] = 340;
  vocab["hel"] = 341;
  vocab["hell"] = 342;
  vocab["hello"] = 343;
  vocab["\xE2\x96\x81w"] = 345;
  vocab["\xE2\x96\x81wo"] = 346;
  vocab["\xE2\x96\x81wor"] = 347;
  vocab["\xE2\x96\x81worl"] = 348;
  vocab["\xE2\x96\x81world"] = 349;

  return nlohmann::json{
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({{{"id", 1}, {"content", "<eos>"}, {"special", true}},
                              {{"id", 2}, {"content", "<bos>"}, {"special", true}},
                              {{"id", 300}, {"content", "\n"}, {"special", false}}})},
      {"normalizer", nlohmann::json{{"type", "NFC"}}},
      {"pre_tokenizer", {{"type", "Metaspace"}, {"replacement", "\xE2\x96\x81"}, {"prepend_scheme", "first"}}},
      {"post_processor", nullptr},
      {"model",
       {{"type", "BPE"},
        {"unk_token", "<unk>"},
        {"fuse_unk", true},
        {"byte_fallback", true},
        {"ignore_merges", false},
        {"vocab", vocab},
        {"merges",
         nlohmann::json::array({nlohmann::json::array({"\xE2\x96\x81", "\xE2\x96\x81"}),
                                nlohmann::json::array({"h", "e"}), nlohmann::json::array({"he", "l"}),
                                nlohmann::json::array({"hel", "l"}), nlohmann::json::array({"hell", "o"}),
                                nlohmann::json::array({"\xE2\x96\x81", "w"}), nlohmann::json::array({"\xE2\x96\x81w", "o"}),
                                nlohmann::json::array({"\xE2\x96\x81wo", "r"}),
                                nlohmann::json::array({"\xE2\x96\x81wor", "l"}),
                                nlohmann::json::array({"\xE2\x96\x81worl", "d"})})}}},
  }
      .dump();
}

std::string make_large_doc(std::size_t min_bytes, std::string_view line_unit) {
  std::string out;
  out.reserve(min_bytes + line_unit.size() + 64u);
  while (out.size() < min_bytes) out.append(line_unit);
  return out;
}

}  // namespace

int main() {
  return check::run("tokenizer_encode_pool_tsan_torture", [] {
    auto shared_pool = std::make_shared<EncodePool>(4);
    const Tokenizer qwen(check::repo("native/assets/qwen2-tokenizer"), {}, shared_pool);
    const Tokenizer gemma = Tokenizer::from_json(build_gemma_json(), {}, shared_pool);

    const std::string short_qwen = "Hello, world! Caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 123456.";
    const std::string short_gemma = "hello  world\nhello world\n";
    const std::string big_qwen = make_large_doc(136u * 1024u, "Hello world! Caf\xC3\xA9 don't 123456.\n");
    const std::string big_gemma = make_large_doc(136u * 1024u, "hello  world e\xCC\x81\nhello   world<eos>");

    std::string bad_chunk0 = big_qwen;
    bad_chunk0[128u] = static_cast<char>(0xFF);
    bad_chunk0[129u] = static_cast<char>(0xFE);

    std::string bad_chunk2 = big_qwen;
    bad_chunk2[40u * 1024u] = static_cast<char>(0xFF);
    bad_chunk2[40u * 1024u + 1u] = static_cast<char>(0xFE);

    std::string bad_last = big_qwen;
    bad_last.back() = static_cast<char>(0xFF);

    const auto want_short_qwen = qwen.encode(short_qwen, EncodeOptions{.max_threads = 1});
    const auto want_short_gemma = gemma.encode(short_gemma, EncodeOptions{.max_threads = 1});
    const auto want_big_qwen = qwen.encode(big_qwen, EncodeOptions{.max_threads = 1});
    const auto want_big_gemma = gemma.encode(big_gemma, EncodeOptions{.max_threads = 1});
    const std::string want_decode_qwen = qwen.decode(want_short_qwen);
    const std::string want_decode_gemma = gemma.decode_lossy(want_short_gemma);

    constexpr int k_threads = 8;
    constexpr int k_rounds = 4;
    std::barrier start_gate(k_threads);
    std::atomic<int> failures{0};

    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int tid = 0; tid < k_threads; ++tid) {
      workers.emplace_back([&, tid] {
        start_gate.arrive_and_wait();
        for (int round = 0; round < k_rounds; ++round) {
          const int mode = (tid + round) % 8;
          try {
            if (mode == 0) {
              if (qwen.encode(short_qwen) != want_short_qwen) failures.fetch_add(1, std::memory_order_relaxed);
            } else if (mode == 1) {
              if (gemma.encode(short_gemma) != want_short_gemma) failures.fetch_add(1, std::memory_order_relaxed);
            } else if (mode == 2) {
              if (qwen.encode(big_qwen) != want_big_qwen) failures.fetch_add(1, std::memory_order_relaxed);
            } else if (mode == 3) {
              if (gemma.encode(big_gemma) != want_big_gemma) failures.fetch_add(1, std::memory_order_relaxed);
            } else if (mode == 4 || mode == 5 || mode == 6) {
              const std::string& bad = (mode == 4) ? bad_chunk0 : (mode == 5 ? bad_chunk2 : bad_last);
              bool threw = false;
              try {
                (void)qwen.encode(bad);
              } catch (const std::invalid_argument&) {
                threw = true;
              }
              if (!threw) failures.fetch_add(1, std::memory_order_relaxed);
            } else {
              if (qwen.decode(want_short_qwen) != want_decode_qwen ||
                  gemma.decode_lossy(want_short_gemma) != want_decode_gemma) {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
            }
          } catch (...) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (std::thread& t : workers) t.join();

    require(failures.load(std::memory_order_acquire) == 0, "TSan torture had mismatches or unexpected exceptions");
    require(shared_pool->active_threads() == 4, "shared EncodePool(4) must have 4 active threads");
    std::printf("tokenizer_encode_pool_tsan_torture: 8 threads x %d rounds mixed parallel+error+decode passed\n",
                k_rounds);
  });
}
