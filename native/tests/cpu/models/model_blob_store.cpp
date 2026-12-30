#include "common/bf16_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "models/common/blob_store.h"
#include "models/h3/cache.h"
#include "models/h3/config.h"
#include "models/h3/options.h"
#include "tela/version.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::require;

using check::ScratchDir;

void write_raw(const fs::path& p, const void* data, std::size_t bytes) {
  fs::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "cannot open " + p.string());
  const bool ok = bytes == 0 || std::fwrite(data, 1, bytes, fp) == bytes;
  const int closed = std::fclose(fp);
  require(ok && closed == 0, "write failed on " + p.string());
}

void write_text(const fs::path& p, std::string_view text) { write_raw(p, text.data(), text.size()); }

std::vector<std::byte> read_raw(const fs::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  require(in.is_open(), "cannot read " + p.string());
  const std::streamoff sz = in.tellg();
  require(sz >= 0, "tellg failed on " + p.string());
  std::vector<std::byte> buf(static_cast<std::size_t>(sz));
  in.seekg(0, std::ios::beg);
  if (sz > 0) require(bool(in.read(reinterpret_cast<char*>(buf.data()), sz)), "read failed on " + p.string());
  return buf;
}

std::vector<std::byte> make_bytes(std::size_t n, std::uint8_t seed) {
  std::vector<std::byte> out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = static_cast<std::byte>((i * 131u + seed * 17u + (i >> 5)) & 0xffu);
  return out;
}

std::string key_for(std::string_view label) { return Sha256::hex_of(label.data(), label.size()); }

void test_round_trip_and_invalid_keys(const fs::path& root) {
  const BlobStore disabled;
  require(!disabled.enabled(), "default BlobStore must be disabled");
  std::vector<std::byte> out;
  const std::string k0 = key_for("k0");
  disabled.store(k0, make_bytes(16, 1));
  require(!disabled.load(k0, out), "disabled store must miss");

  const fs::path dir = root / "rt";
  const BlobStore store(dir, 7);
  require(store.enabled(), "dir-backed BlobStore must be enabled");

  const std::vector<std::byte> empty_payload;
  const std::vector<std::byte> payload = make_bytes(4096 + 37, 5);
  const std::string k_empty = key_for("empty");
  const std::string k_data = key_for("data");

  store.store(k_empty, empty_payload);
  store.store(k_data, payload);
  require(store.load(k_empty, out) && out.empty(), "empty payload must round-trip");
  require(store.load(k_data, out) && out == payload, "binary payload must round-trip bit-exact");

  store.store("../escape", payload);
  store.store("ABCDEF", payload);
  require(!store.load("../escape", out), "invalid key must be rejected");
  require(!store.load("ABCDEF", out), "short/uppercase key must be rejected");
}

void test_corrupt_self_heal(const fs::path& root) {
  const fs::path dir = root / "corrupt";
  const BlobStore store(dir, 3);
  const std::string key = key_for("heal");
  const std::string other = key_for("other");
  const std::vector<std::byte> payload = make_bytes(256, 9);
  const fs::path entry = store.entry_path(key);
  std::vector<std::byte> out;

  auto expect_healed = [&](const char* label) {
    require(!store.load(key, out), std::string(label) + ": must fail load");
    require(!fs::exists(entry), std::string(label) + ": corrupt entry must be unlinked");
  };

  store.store(key, payload);
  const std::vector<std::byte> good = read_raw(entry);
  require(good.size() == 52 + payload.size(), "envelope size must be 52 + payload");

  write_raw(entry, good.data(), 10);
  expect_healed("truncated header");

  write_raw(entry, good.data(), good.size() - 5);
  expect_healed("truncated payload");

  {
    std::vector<std::byte> bad = good;
    bad.push_back(std::byte{0x7f});
    write_raw(entry, bad.data(), bad.size());
    expect_healed("trailing garbage");
  }
  {
    std::vector<std::byte> bad = good;
    bad[0] = std::byte{'X'};
    write_raw(entry, bad.data(), bad.size());
    expect_healed("wrong magic");
  }
  {
    std::vector<std::byte> bad = good;
    const std::uint32_t wrong_ver = 99;
    std::memcpy(bad.data() + 8, &wrong_ver, sizeof(wrong_ver));
    write_raw(entry, bad.data(), bad.size());
    expect_healed("wrong version");
  }
  {
    store.store(other, payload);
    const std::vector<std::byte> other_bytes = read_raw(store.entry_path(other));
    write_raw(entry, other_bytes.data(), other_bytes.size());
    expect_healed("wrong embedded key");
  }

  store.store(key, payload);
  require(store.load(key, out) && out == payload, "store must recover after self-heal");
}

void test_unreadable_never_unlinks(const fs::path& root) {
  const fs::path dir = root / "no_unlink";
  const BlobStore store(dir, 1);
  const std::string k_valid = key_for("valid_keep");
  const std::string k_miss = key_for("missing");
  const std::string k_dir = key_for("dir_at_entry");
  const std::vector<std::byte> payload = make_bytes(128, 11);
  std::vector<std::byte> out;

  store.store(k_valid, payload);
  require(!store.load(k_miss, out), "missing key must miss");
  require(fs::exists(store.entry_path(k_valid)), "missing lookup must not touch valid entry");

  const fs::path dir_entry = store.entry_path(k_dir);
  fs::create_directories(dir_entry);
  require(!store.load(k_dir, out), "directory at entry path must miss");
  require(fs::is_directory(dir_entry), "directory at entry path must not be removed");

  const fs::path valid_path = store.entry_path(k_valid);
  std::error_code ec;
  fs::permissions(valid_path, fs::perms::none, fs::perm_options::replace, ec);
  if (!ec) {
    const bool blocked = !std::ifstream(valid_path, std::ios::binary).is_open();
    if (blocked) {
      require(!store.load(k_valid, out), "unreadable entry must return false");
      require(fs::exists(valid_path), "unreadable entry must NEVER be unlinked");
    }
    fs::permissions(valid_path, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, ec);
  }
  require(store.load(k_valid, out) && out == payload, "valid entry must still load intact");
}

void test_lru_eviction(const fs::path& root) {
  const fs::path dir = root / "lru";
  const std::vector<std::byte> payload = make_bytes(200, 3);
  const std::size_t entry_bytes = 52 + payload.size();
  const BlobStore store(dir, 1, entry_bytes * 2 + 16);

  const std::string ka = key_for("lru_a");
  const std::string kb = key_for("lru_b");
  const std::string kc = key_for("lru_c");

  store.store(ka, payload);
  store.store(kb, make_bytes(200, 4));

  const auto now = fs::file_time_type::clock::now();
  fs::last_write_time(store.entry_path(ka), now - std::chrono::seconds(120));
  fs::last_write_time(store.entry_path(kb), now - std::chrono::seconds(60));

  std::vector<std::byte> out;
  require(store.load(ka, out) && out == payload, "load(A) must hit and refresh mtime");

  const std::vector<std::byte> payload_c = make_bytes(200, 5);
  store.store(kc, payload_c);

  require(fs::exists(store.entry_path(ka)), "LRU-touched A must survive eviction");
  require(!fs::exists(store.entry_path(kb)), "least-recently-used B must be evicted");
  require(fs::exists(store.entry_path(kc)), "newly written C must survive eviction");
  require(store.load(kc, out) && out == payload_c, "C must load bit-exact");

  const BlobStore tiny(root / "lru_tiny", 1, 64);
  const std::string k_big = key_for("bigger_than_cap");
  const std::vector<std::byte> big = make_bytes(512, 7);
  tiny.store(k_big, big);
  require(tiny.load(k_big, out) && out == big, "single entry larger than cap must not evict itself");
}

void test_stale_temp_sweep(const fs::path& root) {
  const fs::path dir = root / "sweep";
  fs::create_directories(dir);
  std::uint64_t dead_pid = 99999991ULL;
  while (os::is_process_alive(dead_pid)) ++dead_pid;

  const fs::path dead_tmp = dir / (key_for("d") + ".blob.tmp." + std::to_string(dead_pid) + ".0");
  const fs::path alive_tmp = dir / (key_for("a") + ".blob.tmp." + std::to_string(os::process_id()) + ".0");
  write_text(dead_tmp, "stale");
  write_text(alive_tmp, "in_flight");

  const BlobStore store(dir, 1);
  const std::string k = key_for("good");
  const std::vector<std::byte> payload = make_bytes(64, 2);
  store.store(k, payload);

  require(!fs::exists(dead_tmp), "dead-PID .tmp must be swept on first BlobStore use");
  require(fs::exists(alive_tmp), "alive-PID .tmp must NOT be swept");
  std::vector<std::byte> out;
  require(store.load(k, out) && out == payload, "good entry must load after sweep");
}

void test_concurrent_rw_tsan(const fs::path& root) {
  const fs::path dir = root / "concurrent";
  const std::array<std::string, 4> keys = {key_for("c0"), key_for("c1"), key_for("c2"), key_for("c3")};
  const std::array<std::vector<std::byte>, 2> variants = {make_bytes(1024, 13), make_bytes(1024, 29)};
  const BlobStore store(dir, 4, (52 + 1024) * 3);

  constexpr int k_threads = 8;
  constexpr int k_iters = 40;
  std::atomic<int> errors{0};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      std::vector<std::byte> out;
      for (int i = 0; i < k_iters; ++i) {
        const std::string& k = keys[std::size_t(t + i) % keys.size()];
        store.store(k, variants[std::size_t(t + i) & 1u]);
        if (store.load(k, out)) {
          if (out != variants[0] && out != variants[1]) errors.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (std::thread& th : threads) th.join();
  require(errors.load() == 0, "concurrent store/load must never observe torn bytes");
}

void test_unwritable_dir_no_throw(const fs::path& root) {
  const fs::path blocker = root / "blocker_file";
  write_text(blocker, "not a directory");
  const BlobStore store(blocker / "prompts", 1);
  const std::string k = key_for("unwritable");
  const std::vector<std::byte> payload = make_bytes(32, 6);
  store.store(k, payload);
  store.store(k, payload);
  std::vector<std::byte> out;
  require(!store.load(k, out), "unwritable dir store must gracefully miss without throwing");
}

void test_codec_paths_prompt_dir() {
  require(engine::CodecPaths{}.prompt_dir.empty(), "hand-constructed CodecPaths must default to empty prompt_dir");
  const model::Options opts;
  const engine::CodecPaths normal = model::make_codec_paths(opts, model::CodecPathScope::full);
  const engine::CodecPaths refmod = model::make_codec_paths(opts, model::CodecPathScope::refmod);
  const engine::CodecPaths decode = model::make_codec_paths(opts, model::CodecPathScope::decode);
  require(normal.prompt_dir == parse::default_cache_dir() / "prompts",
          "make_codec_paths must populate prompt_dir under default_cache_dir()/prompts");
  require(refmod.prompt_dir.empty() && refmod.image_vae.empty() && refmod.text_encoder.empty(),
          "refmod CodecPaths must clear prompt_dir, text_encoder, and image_vae");
  require(decode.prompt_dir.empty() && decode.text_encoder.empty() && decode.image_vae == opts.image_vae,
          "decode CodecPaths must clear prompt_dir/text_encoder while preserving image_vae for 1-frame stills");
  require(!normal.is_oneshot, "make_codec_paths defaults is_oneshot to false");

  const std::string_view cli_pairs[] = {"one-shot=on"};
  const engine::Options parsed_common = engine::parse(cli_pairs);
  const model::Options parsed_h3 = model::parse(parsed_common);
  require(parsed_h3.is_oneshot && model::make_codec_paths(parsed_h3, model::CodecPathScope::full).is_oneshot,
          "one-shot=on must survive engine::parse -> model::parse -> make_codec_paths");

  engine::Options direct_common;
  direct_common.is_oneshot = true;
  const model::Options direct_h3 = model::parse(direct_common);
  require(direct_h3.is_oneshot && model::make_codec_paths(direct_h3, model::CodecPathScope::full).is_oneshot,
          "direct common.is_oneshot=true must survive model::parse -> make_codec_paths");

  engine::Options cleared_common = parsed_common;
  cleared_common.is_oneshot = false;
  const model::Options cleared_h3 = model::parse(cleared_common);
  require(!cleared_h3.is_oneshot && !model::make_codec_paths(cleared_h3, model::CodecPathScope::full).is_oneshot,
          "programmatic common.is_oneshot=false override must clear one-shot=on history");
}

void test_codecs_oneshot_status_and_atomic_reconfigure(const fs::path& root) {
  const fs::path tok_dir = root / "oneshot_tok";
  write_text(tok_dir / "vocab.json", "{\"a\":1}");
  write_text(tok_dir / "merges.txt", "a b\n");

  engine::CodecPaths off_paths;
  off_paths.tokenizer = tok_dir;
  off_paths.is_preload_codecs = false;
  off_paths.is_oneshot = true;
  engine::Codecs oneshot_codecs(off_paths);
  const engine::ResidencyStatus init_st = oneshot_codecs.residency_status();
  require(std::string_view(init_st.degraded_reason).empty() && init_st.aux_evictions == 0,
          "oneshot Codecs with preload disabled must report empty degraded_reason");
  oneshot_codecs.finish_encode();
  require(std::string_view(oneshot_codecs.residency_status().degraded_reason).empty(),
          "oneshot Codecs after finish_encode must keep empty degraded_reason");

  const fs::path bad_te = root / "bad_text_encoder.safetensors";
  write_text(bad_te, "not a safetensors header");
  engine::CodecPaths preload_oneshot;
  preload_oneshot.text_encoder = bad_te;
  preload_oneshot.tokenizer = tok_dir;
  preload_oneshot.is_preload_codecs = true;
  preload_oneshot.is_oneshot = true;
  engine::Codecs guarded(preload_oneshot);
  require(!guarded.has_resident_text() && std::string_view(guarded.residency_status().degraded_reason).empty(),
          "oneshot Codecs must not eagerly preload even when preload_codecs=true");

  bool threw = false;
  try {
    guarded.configure(std::size_t(16) << 30, true, 0, false);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "switching oneshot->reusable with invalid text_encoder must throw during staged preload");
  guarded.set_peer_host_need(std::numeric_limits<std::size_t>::max() / 2);
  guarded.finish_encode();
  const engine::ResidencyStatus after_fail = guarded.residency_status();
  require(!guarded.has_resident_text() && std::string_view(after_fail.degraded_reason).empty(),
          "failed reconfigure must preserve committed oneshot policy even under forced host RAM pressure");
}

void test_h3_prompt_key_and_pack(const fs::path& root) {
  const fs::path tok_dir = root / "tok";
  const fs::path ckpt_a = root / "qwen_a.safetensors";
  const fs::path ckpt_b = root / "qwen_b.safetensors";
  const fs::path plato_a = root / "plato_a.safetensors";
  const fs::path plato_b = root / "plato_b.safetensors";
  write_text(tok_dir / "vocab.json", "{\"a\":1}");
  write_text(tok_dir / "merges.txt", "a b\n");
  write_text(ckpt_a, "weights_a");
  write_text(ckpt_b, "weights_a");
  write_text(plato_a, "plato_a");
  write_text(plato_b, "plato_b");

  std::vector<std::uint8_t> sheet_rgb(4 * 4 * 3, 42u);
  std::vector<std::uint8_t> guide_rgb(4 * 4 * 3, 99u);
  std::vector<text_encoder::Picture> sheets = {{sheet_rgb.data(), 4, 4, {1, 0, 1}, 1}};
  text_encoder::Clip clip;
  clip.prompt = "A photorealistic diner portrait.";
  clip.standalone_audio_count = 1;
  clip.prefix_segments = {"<Video 1>: ", "<Picture 1>: "};
  text_encoder::Video gv;
  gv.has_soundtrack = true;
  gv.label_index = 1;
  gv.audio_label_index = 1;
  gv.vision_keep = {1, 1, 0};
  gv.frames.push_back({guide_rgb.data(), 4, 4, {}, 0});
  clip.videos.push_back(std::move(gv));

  auto make_base = [&] {
    return engine::PromptKeyInputs{
        .version = TELA_VERSION,
        .text_encoder = ckpt_a,
        .tokenizer_dir = tok_dir,
        .plato_key = plato_a,
        .text_precision = text_encoder::WeightPrecision::int8,
        .picture_label = "<Picture %d>: ",
        .sheets = sheets,
        .clip = &clip,
    };
  };

  const std::string base_key = engine::prompt_blob_key(make_base());
  require(base_key.size() == 64, "prompt_blob_key must return 64-char SHA-256 hex");
  require(base_key == engine::prompt_blob_key(make_base()), "prompt_blob_key must be deterministic");

  auto check_diff = [&](const char* what, auto mutate) {
    auto in = make_base();
    auto sheets_copy = sheets;
    auto sheet_rgb_copy = sheet_rgb;
    auto guide_rgb_copy = guide_rgb;
    auto clip_copy = clip;
    sheets_copy[0].rgb = sheet_rgb_copy.data();
    clip_copy.videos[0].frames[0].rgb = guide_rgb_copy.data();
    in.sheets = sheets_copy;
    in.clip = &clip_copy;
    mutate(in, sheets_copy, sheet_rgb_copy, clip_copy, guide_rgb_copy);
    require(engine::prompt_blob_key(in) != base_key, std::string("prompt_blob_key must change when ") + what);
  };

  check_diff("TELA_VERSION changes", [](auto& in, auto&, auto&, auto&, auto&) { in.version = "9.9.9"; });
  check_diff("text_encoder filename changes", [&](auto& in, auto&, auto&, auto&, auto&) { in.text_encoder = ckpt_b; });
  check_diff("text_precision changes", [](auto& in, auto&, auto&, auto&, auto&) {
    in.text_precision = text_encoder::WeightPrecision::w4a8;
  });
  check_diff("plato_key removed", [](auto& in, auto&, auto&, auto&, auto&) { in.plato_key.clear(); });
  check_diff("plato_key changed", [&](auto& in, auto&, auto&, auto&, auto&) { in.plato_key = plato_b; });
  check_diff("picture_label changes", [](auto& in, auto&, auto&, auto&, auto&) { in.picture_label = "Picture %d: "; });
  check_diff("sheet pixel changes", [](auto&, auto&, auto& srgb, auto&, auto&) { srgb[5] ^= 1u; });
  check_diff("sheet label_index changes", [](auto&, auto& sh, auto&, auto&, auto&) { sh[0].label_index = 2; });
  check_diff("sheet vision_keep changes", [](auto&, auto& sh, auto&, auto&, auto&) { sh[0].vision_keep[1] = 1; });
  check_diff("prompt text changes", [](auto&, auto&, auto&, auto& cl, auto&) { cl.prompt += "!"; });
  check_diff("standalone_audio_count changes", [](auto&, auto&, auto&, auto& cl, auto&) { cl.standalone_audio_count = 2; });
  check_diff("prefix_segments changes", [](auto&, auto&, auto&, auto& cl, auto&) { cl.prefix_segments.push_back("x"); });
  check_diff("guide soundtrack changes", [](auto&, auto&, auto&, auto& cl, auto&) { cl.videos[0].has_soundtrack = false; });
  check_diff("guide vision_keep changes", [](auto&, auto&, auto&, auto& cl, auto&) { cl.videos[0].vision_keep[2] = 1; });
  check_diff("guide frame pixel changes", [](auto&, auto&, auto&, auto&, auto& grgb) { grgb[7] ^= 1u; });

  write_text(tok_dir / "vocab.json", "{\"a\":1,\"b\":2}");
  require(engine::prompt_blob_key(make_base()) != base_key, "vocab.json size change must invalidate key");
  write_text(tok_dir / "vocab.json", "{\"a\":1}");
  const std::string after_vocab = engine::prompt_blob_key(make_base());
  write_text(tok_dir / "merges.txt", "a b\nc d\n");
  require(engine::prompt_blob_key(make_base()) != after_vocab, "merges.txt size change must invalidate key");

  engine::Prompt orig;
  const std::size_t rows = 3;
  orig.tags = {1, 2, 0};
  orig.keep = {1, 0, 1, 1};
  orig.states.resize(rows * std::size_t(model::text_dim));
  for (std::size_t i = 0; i < orig.states.size(); ++i) {
    __nv_bfloat16_raw raw{};
    raw.x = static_cast<std::uint16_t>((i * 37u + 0x3f80u) & 0xffffu);
    orig.states[i] = __nv_bfloat16(raw);
  }

  const BlobStore store(root / "prompts", engine::k_prompt_blob_version);
  const std::vector<std::byte> packed = engine::pack_prompt(orig);
  store.store(base_key, packed);
  std::vector<std::byte> loaded_blob;
  engine::Prompt restored;
  require(store.load(base_key, loaded_blob), "stored prompt blob must load");
  require(engine::unpack_prompt(loaded_blob, restored), "stored prompt blob must unpack");
  require(restored.tags == orig.tags && restored.keep == orig.keep, "tags and keep must round-trip bit-exact");
  require(restored.states.size() == orig.states.size() &&
              std::memcmp(restored.states.data(), orig.states.data(), orig.states.size() * sizeof(__nv_bfloat16)) == 0,
          "states must round-trip bit-exact");

  engine::Prompt bad_out;
  require(!engine::unpack_prompt(std::span<const std::byte>(packed.data(), 12), bad_out),
          "short prompt payload must be rejected");
  {
    std::vector<std::byte> bad = packed;
    const std::uint64_t bad_states = orig.states.size() - 1;
    std::memcpy(bad.data(), &bad_states, 8);
    require(!engine::unpack_prompt(bad, bad_out), "state_count != tag_bytes * text_dim must be rejected");
  }
  {
    std::vector<std::byte> bad = packed;
    const std::uint64_t overflow_tags = std::numeric_limits<std::uint64_t>::max();
    std::memcpy(bad.data() + 8, &overflow_tags, 8);
    require(!engine::unpack_prompt(bad, bad_out), "overflow tag_bytes must be rejected");
  }
  {
    std::vector<std::byte> bad = packed;
    bad.pop_back();
    require(!engine::unpack_prompt(bad, bad_out), "truncated prompt payload must be rejected");
  }
}

}

int main() {
  const ScratchDir tmp("model_blob_store");
  test_round_trip_and_invalid_keys(tmp.dir);
  test_corrupt_self_heal(tmp.dir);
  test_unreadable_never_unlinks(tmp.dir);
  test_lru_eviction(tmp.dir);
  test_stale_temp_sweep(tmp.dir);
  test_concurrent_rw_tsan(tmp.dir);
  test_unwritable_dir_no_throw(tmp.dir);
  test_codec_paths_prompt_dir();
  test_codecs_oneshot_status_and_atomic_reconfigure(tmp.dir);
  test_h3_prompt_key_and_pack(tmp.dir);
  return 0;
}
