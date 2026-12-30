#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors_cuda.h"
#include "core/sha256.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

void write_f32_shard(const fs::path& path, const std::vector<std::pair<std::string, std::vector<float>>>& items) {
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(items.size());
  for (const auto& [name, vals] : items) {
    views.push_back({name, TensorView{Dtype::f32, {static_cast<std::int64_t>(vals.size())},
                                      reinterpret_cast<const std::byte*>(vals.data()),
                                      vals.size() * sizeof(float), 0}});
  }
  write_safetensors(path, views);
}

using check::TempDir;


void test_safetensors_sharded() {
  TempDir root("safetensors_sharded_test");

  {
    const fs::path single_dir = root.dir / "single";
    const fs::path single_file = single_dir / "model.safetensors";
    write_f32_shard(single_file, {{"a", {1.f, 2.f, 3.f, 4.f}}});

    Safetensors st(single_file);
    check::require(st.shard_count() == 1, "single shard count == 1");
    const os::MappedFile& m = st.mapped();
    check::require(&st.shard(0) == &m, "shard(0) matches mapped()");
    check::require(st.total_bytes() == m.size(), "single total_bytes == file size");
    check::require(st.config_dir() == single_dir, "single config_dir");
    const TensorView& v = st.at("a");
    check::require(v.shard == 0, "single tensor shard == 0");
    const ByteSource s = st.slice(v);
    check::require(s.file == &m && s.bytes == v.bytes, "single slice file matches mapped()");
    st.advise_dontneed();
    st.advise_dontneed(v.data, v.bytes);

    Safetensors by_dir(single_dir);
    check::require(by_dir.shard_count() == 1 && by_dir.has("a"), "dir open single safetensors");
    check::require(by_dir.config_dir() == single_dir, "dir single config_dir");
  }

  {
    const fs::path sharded_dir = root.dir / "sharded";
    const std::vector<float> v0 = {10.f, 20.f, 30.f};
    const std::vector<float> v1 = {40.f, 50.f};
    const std::vector<float> v2 = {60.f, 70.f, 80.f, 90.f};
    write_f32_shard(sharded_dir / "model-00001-of-00003.safetensors", {{"t0", v0}});
    write_f32_shard(sharded_dir / "model-00002-of-00003.safetensors", {{"t1", v1}});
    write_f32_shard(sharded_dir / "model-00003-of-00003.safetensors", {{"t2", v2}});
    const fs::path idx = sharded_dir / "model.safetensors.index.json";
    check::write_text(idx, R"({
      "metadata": {"total_size": 36},
      "weight_map": {
        "t2": "model-00003-of-00003.safetensors",
        "t0": "model-00001-of-00003.safetensors",
        "t1": "model-00002-of-00003.safetensors"
      }
    })");

    Safetensors st(idx);
    check::require(st.shard_count() == 3, "3 shards loaded");
    check::require(st.config_dir() == sharded_dir, "sharded config_dir");
    check::require(!check::error_of([&] { (void)st.mapped(); }).empty(), "mapped() throws on multi-shard");
    check::require(!check::error_of([&] { (void)st.shard(3); }).empty(), "shard(3) throws out_of_range");
    check::require(st.total_bytes() == st.shard(0).size() + st.shard(1).size() + st.shard(2).size(),
                   "total_bytes sums all 3 shards");

    const std::array<std::pair<const char*, std::vector<float>>, 3> expected = {{
        {"t0", v0},
        {"t1", v1},
        {"t2", v2},
    }};
    for (std::uint16_t i = 0; i < 3; ++i) {
      const TensorView& tv = st.at(expected[i].first);
      check::require(tv.shard == i, "deterministic sorted shard index");
      check::require(tv.bytes == expected[i].second.size() * sizeof(float), "byte count");
      check::require(std::memcmp(tv.data, expected[i].second.data(), tv.bytes) == 0, "exact tensor bytes");
      const ByteSource by_view = st.slice(tv);
      const ByteSource by_ptr = st.slice(tv.data, tv.bytes);
      check::require(by_view.file == &st.shard(i), "slice(view) owns exact shard");
      check::require(by_ptr.file == by_view.file && by_ptr.offset_bytes == by_view.offset_bytes,
                     "slice(ptr, bytes) matches slice(view)");
      st.advise_dontneed(tv.data, tv.bytes);
    }
    st.advise_dontneed();

    const std::array<const os::MappedFile*, 3> orig_ptrs = {&st.shard(0), &st.shard(1), &st.shard(2)};
    Safetensors moved(std::move(st));
    for (std::size_t i = 0; i < 3; ++i)
      check::require(&moved.shard(i) == orig_ptrs[i], "move preserves MappedFile pointer stability");

    Safetensors by_dir(sharded_dir);
    check::require(by_dir.shard_count() == 3 && by_dir.has("t0") && by_dir.has("t2"), "dir open sharded index");
    check::require(by_dir.config_dir() == sharded_dir, "dir sharded config_dir");
  }

  {
    const fs::path pipe_root = root.dir / "hf_pipeline";
    const fs::path tx_dir = pipe_root / "transformer";
    write_f32_shard(tx_dir / "diffusion_pytorch_model-00001-of-00002.safetensors", {{"w0", {1.f}}});
    write_f32_shard(tx_dir / "diffusion_pytorch_model-00002-of-00002.safetensors", {{"w1", {2.f}}});
    check::write_text(tx_dir / "diffusion_pytorch_model.safetensors.index.json", R"({
      "weight_map": {
        "w0": "diffusion_pytorch_model-00001-of-00002.safetensors",
        "w1": "diffusion_pytorch_model-00002-of-00002.safetensors"
      }
    })");

    Safetensors st(pipe_root);
    check::require(st.shard_count() == 2 && st.has("w0") && st.has("w1"), "HF pipeline root resolves transformer/");
    check::require(st.config_dir() == tx_dir, "HF pipeline config_dir points to transformer/");
  }

  {
    const fs::path neg = root.dir / "neg_escape";
    check::write_text(neg / "model.safetensors.index.json",
                    R"({"weight_map": {"a": "../escape.safetensors"}})");
    check::require(!check::error_of([&] { Safetensors s(neg); }).empty(), "path traversal throws");
  }

  {
    const fs::path neg = root.dir / "neg_missing";
    check::write_text(neg / "model.safetensors.index.json",
                    R"({"weight_map": {"a": "missing.safetensors"}})");
    check::require(!check::error_of([&] { Safetensors s(neg); }).empty(), "missing shard throws");
  }

  {
    const fs::path neg = root.dir / "neg_dup";
    write_f32_shard(neg / "s1.safetensors", {{"dup", {1.f}}});
    write_f32_shard(neg / "s2.safetensors", {{"dup", {2.f}}});
    check::write_text(neg / "model.safetensors.index.json",
                    R"({"weight_map": {"dup": "s1.safetensors", "other": "s2.safetensors"}})");
    check::require(!check::error_of([&] { Safetensors s(neg); }).empty(), "duplicate tensor across shards throws");
  }

  {
    const fs::path neg = root.dir / "neg_mismatch";
    write_f32_shard(neg / "s1.safetensors", {{"a", {1.f}}});
    write_f32_shard(neg / "s2.safetensors", {{"b", {2.f}}});
    check::write_text(neg / "model.safetensors.index.json",
                    R"({"weight_map": {"a": "s2.safetensors", "b": "s1.safetensors"}})");
    check::require(!check::error_of([&] { Safetensors s(neg); }).empty(), "corrupt weight_map shard throws");
  }
}

void test_safetensors_errors() {
  check::require(!check::error_of([] { Safetensors("/no/such/file.safetensors"); }).empty(),
                 "a missing file throws");

  TempDir root("safetensors_errors_test");
  const fs::path overflow = root.dir / "overflow.safetensors";
  const std::string hdr = R"({"bad":{"dtype":"I8","shape":[4294967296,4294967296],"data_offsets":[0,0]}})";
  const std::uint64_t n = hdr.size();
  std::FILE* fp = os::open_file_write(overflow);
  check::require(fp != nullptr, "open overflow scratch");
  check::require(std::fwrite(&n, 8, 1, fp) == 1 && std::fwrite(hdr.data(), 1, n, fp) == n, "write overflow");
  std::fclose(fp);
  check::require(!check::error_of([&] { Safetensors bad(overflow); }).empty(), "shape overflow throws");

  const fs::path synth = root.dir / "synth_roundtrip.safetensors";
  std::byte odd[3] = {std::byte{1}, std::byte{2}, std::byte{3}};
  std::uint16_t f16_vals[4] = {0x3c00, 0x4000, 0x4200, 0x4400};
  float f32_vals[3] = {1.5f, -2.25f, 3.75f};
  double f64_vals[2] = {0.125, -4.5};
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"odd", {Dtype::i8, {3}, odd, sizeof(odd)}},
      {"half", {Dtype::f16, {4}, reinterpret_cast<const std::byte*>(f16_vals), sizeof(f16_vals)}},
      {"single", {Dtype::f32, {3}, reinterpret_cast<const std::byte*>(f32_vals), sizeof(f32_vals)}},
      {"wide", {Dtype::f64, {2}, reinterpret_cast<const std::byte*>(f64_vals), sizeof(f64_vals)}},
  };
  write_safetensors(synth, tensors);
  {
    Safetensors back(synth);
    check::require(back.names().size() == tensors.size(), "synthetic roundtrip keeps every tensor");
    for (const auto& [name, view] : tensors) {
      const auto& got = back.at(name);
      check::require(got.dtype == view.dtype && got.shape == view.shape && got.bytes == view.bytes &&
                         std::memcmp(got.data, view.data, view.bytes) == 0,
                     "synthetic roundtrip bytes of " + name);
      const std::size_t align = view.dtype == Dtype::f32 || view.dtype == Dtype::i32 ? 4
                                : view.dtype == Dtype::f64                           ? 8
                                : view.dtype == Dtype::i8 || view.dtype == Dtype::u8 ? 1
                                                                                     : 2;
      check::require(reinterpret_cast<std::uintptr_t>(got.data) % align == 0, "aligned data of " + name);
    }
    const std::string missing = check::error_of([&] { (void)back.at("no.such.tensor"); });
    check::require(missing.find(synth.string()) != std::string::npos &&
                       missing.find("no.such.tensor") != std::string::npos,
                   "missing tensor names file and tensor, got: " + missing);
  }
  fs::resize_file(synth, fs::file_size(synth) - 1);
  check::require(!check::error_of([&] { Safetensors truncated(synth); }).empty(), "truncated synthetic file throws");
}

void test_safetensors_unicode_path_matrix() {
  TempDir root("safetensors_unicode_matrix");
  const std::array<std::pair<const char*, const char*>, 5> k_stems = {{
      {"ascii", "model_ascii"},
      {"cjk_bmp", "\xE7\x99\xBD\xE7\x8C\xAB"},
      {"accented", "caf\xC3\xA9_na\xC3\xAFve"},
      {"non_bmp_surrogate", "\xE7\xBB\x84\xE5\x90\x88\xF0\xA0\xAE\xB7"},
      {"spaces", "my lora 01"},
  }};

  for (const auto& [label, stem_u8] : k_stems) {
    const fs::path sub = root.dir / parse::path_from_utf8(std::string("dir_") + stem_u8);
    const fs::path single = sub / parse::path_from_utf8(std::string(stem_u8) + ".safetensors");
    const std::vector<float> vals = {1.25f, -2.5f, 3.75f, 4.0f};
    write_f32_shard(single, {{"lora_up.weight", vals}});

    const auto resolved_file = Safetensors::try_resolve_checkpoint_path(single);
    check::require(resolved_file.has_value() && *resolved_file == single,
                   std::string(label) + ": try_resolve_checkpoint_path file");
    const auto resolved_dir = Safetensors::try_resolve_checkpoint_path(sub);
    check::require(resolved_dir.has_value() && *resolved_dir == single,
                   std::string(label) + ": try_resolve_checkpoint_path dir");

    Safetensors st(single);
    std::vector<float> got(vals.size());
    read_into(st, "lora_up.weight", got.data(), got.size());
    check::require(got == vals, std::string(label) + ": single Unicode safetensors roundtrip");
    const std::string miss_err = check::error_of([&] { (void)st.at("missing.weight"); });
    check::require(miss_err.find(stem_u8) != std::string::npos,
                   std::string(label) + ": error message preserves UTF-8 filename: " + miss_err);

    const fs::path shard_dir = root.dir / parse::path_from_utf8(std::string("sharded_") + stem_u8);
    const std::string s0 = std::string(stem_u8) + "-00001-of-00002.safetensors";
    const std::string s1 = std::string(stem_u8) + "-00002-of-00002.safetensors";
    write_f32_shard(shard_dir / parse::path_from_utf8(s0), {{"w0", {10.f, 20.f}}});
    write_f32_shard(shard_dir / parse::path_from_utf8(s1), {{"w1", {30.f, 40.f}}});
    const fs::path idx = shard_dir / parse::path_from_utf8(std::string(stem_u8) + ".safetensors.index.json");
    check::write_text(idx, "{\"weight_map\":{\"w0\":\"" + s0 + "\",\"w1\":\"" + s1 + "\"}}");

    const auto resolved_idx = Safetensors::try_resolve_checkpoint_path(shard_dir);
    check::require(resolved_idx.has_value() && *resolved_idx == idx,
                   std::string(label) + ": try_resolve_checkpoint_path sharded Unicode dir");
    Safetensors sharded(shard_dir);
    check::require(sharded.shard_count() == 2 && sharded.has("w0") && sharded.has("w1"),
                   std::string(label) + ": sharded Unicode index load");
    const std::string oob_err = check::error_of([&] { (void)sharded.shard(9); });
    check::require(oob_err.find(stem_u8) != std::string::npos,
                   std::string(label) + ": shard OOB error preserves UTF-8 path");
  }
}

}

int main() {
  return check::run("core_safetensors", [] {
    test_safetensors_sharded();
    test_safetensors_errors();
    test_safetensors_unicode_path_matrix();
  });
}
