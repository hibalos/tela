#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "common/synth_safetensors.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

void write_f32_shard(const fs::path& path,
                     const std::vector<std::pair<std::string, std::vector<float>>>& items,
                     const std::vector<std::pair<std::string, std::string>>& meta = {}) {
  test_synth::StBuilder st;
  for (const auto& [name, vals] : items) {
    st.add_f32(name, {static_cast<std::int64_t>(vals.size())}, vals);
  }
  st.write(path, meta);
}

}

int main() {
  return check::run("safetensors_prefix_filter", [] {
    check::ScratchDir root("safetensors_prefix_filter");

    {
      const fs::path dir = root.dir / "two_shard_missing_s2";
      const std::vector<float> v_embed = {1.f, 2.f, 3.f, 4.f};
      const std::vector<float> v_norm = {5.f, 6.f};
      const std::vector<float> v_shared = {7.f, 8.f, 9.f};
      const fs::path shard1 = dir / "model-00001-of-00002.safetensors";
      write_f32_shard(
          shard1,
          {
              {"model.encoder.embed.weight", v_embed},
              {"model.encoder.norm.weight", v_norm},
              {"model.decoder.shared.weight", v_shared},
          },
          {{"format", "pt"}, {"source", "t5gemma_test"}});
      const fs::path idx = dir / "model.safetensors.index.json";
      check::write_text(idx, R"({
        "weight_map": {
          "model.encoder.embed.weight": "model-00001-of-00002.safetensors",
          "model.encoder.norm.weight": "model-00001-of-00002.safetensors",
          "model.decoder.shared.weight": "model-00001-of-00002.safetensors",
          "model.decoder.layer0.weight": "model-00002-of-00002.safetensors"
        }
      })");

      Safetensors st(idx, "model.encoder.");
      check::require(st.shard_count() == 1, "prefix filter must map only shard 1");
      check::require(st.names().size() == 2, "prefix filter must load exactly 2 matching tensors");
      check::require(st.has("model.encoder.embed.weight"), "missing encoder embed");
      check::require(st.has("model.encoder.norm.weight"), "missing encoder norm");
      check::require(!st.has("model.decoder.shared.weight"), "load_shard must drop non-matching key in shard 1");
      check::require(!st.has("model.decoder.layer0.weight"), "load_index must skip missing shard 2 key");
      check::require(st.metadata().count("format") == 1 && st.metadata().at("format") == "pt",
                     "prefix filter must preserve __metadata__");
      check::require(st.metadata().count("source") == 1 && st.metadata().at("source") == "t5gemma_test",
                     "prefix filter must preserve all __metadata__ entries");
      const TensorView& tv = st.at("model.encoder.embed.weight");
      check::require(tv.bytes == v_embed.size() * sizeof(float) &&
                         std::memcmp(tv.data, v_embed.data(), tv.bytes) == 0,
                     "filtered tensor bytes must match exactly");

      const std::string no_match_err = check::error_of([&] { Safetensors s(idx, "nonexistent."); });
      check::require(no_match_err.find("no tensors matching prefix") != std::string::npos &&
                         no_match_err.find("nonexistent.") != std::string::npos,
                     "0-match index prefix error mismatch: " + no_match_err);

      const std::string full_err = check::error_of([&] { Safetensors s(idx); });
      check::require(full_err.find("model-00002-of-00002.safetensors") != std::string::npos,
                     "empty prefix must fail naming missing shard 2, got: " + full_err);

      Safetensors single(shard1, "model.encoder.");
      check::require(single.names().size() == 2 && !single.has("model.decoder.shared.weight"),
                     "single-shard prefix filter must drop non-matching tensors");
      check::require(single.metadata().count("format") == 1 && single.metadata().at("format") == "pt",
                     "single-shard prefix filter must preserve __metadata__");

      const std::string single_err = check::error_of([&] { Safetensors s(shard1, "nonexistent."); });
      check::require(single_err.find("no tensors matching prefix") != std::string::npos,
                     "0-match single-shard prefix error mismatch: " + single_err);
    }

    {
      const fs::path bad_dir = root.dir / "bad_weight_map_prefix";
      write_f32_shard(bad_dir / "s1.safetensors", {{"model.encoder.a", {1.f}}});
      const fs::path idx = bad_dir / "model.safetensors.index.json";
      check::write_text(idx, R"({
        "weight_map": {
          "model.encoder.a": "s1.safetensors",
          "model.encoder.missing": "s1.safetensors",
          "model.decoder.ignored": "missing_s2.safetensors"
        }
      })");
      const std::string err = check::error_of([&] { Safetensors s(idx, "model.encoder."); });
      check::require(err.find("model.encoder.missing") != std::string::npos,
                     "post-load verification must still catch missing prefixed tensor: " + err);
    }

    {
      const fs::path bb_root = root.dir / "vidu_backbone_index";
      const fs::path bb_dir = bb_root / "backbone";
      write_f32_shard(bb_dir / "model-00001-of-00001.safetensors", {{"w", {1.f, 2.f}}});
      const fs::path bb_idx = bb_dir / "model.safetensors.index.json";
      check::write_text(bb_idx, R"({"weight_map": {"w": "model-00001-of-00001.safetensors"}})");

      const auto tried = Safetensors::try_resolve_checkpoint_path(bb_root);
      check::require(tried.has_value() && *tried == bb_idx,
                     "try_resolve_checkpoint_path must resolve <dir>/backbone/ index");
      check::require(Safetensors::resolve_checkpoint_path(bb_root) == bb_idx,
                     "resolve_checkpoint_path must resolve <dir>/backbone/ index");
      Safetensors st(bb_root);
      check::require(st.has("w") && st.config_dir() == bb_dir, "Safetensors(dir) must open <dir>/backbone/");
    }

    {
      const fs::path fallback_root = root.dir / "empty_transformer_valid_backbone";
      fs::create_directories(fallback_root / "transformer");
      const fs::path bb_file = fallback_root / "backbone" / "model.safetensors";
      write_f32_shard(bb_file, {{"w", {3.f}}});
      const auto tried = Safetensors::try_resolve_checkpoint_path(fallback_root);
      check::require(tried.has_value() && *tried == bb_file,
                     "empty transformer/ must fall through to backbone/model.safetensors");
    }

    {
      const fs::path tx_root = root.dir / "transformer_dir";
      const fs::path tx_file = tx_root / "transformer" / "model.safetensors";
      write_f32_shard(tx_file, {{"w", {4.f}}});
      const auto tried = Safetensors::try_resolve_checkpoint_path(tx_root);
      check::require(tried.has_value() && *tried == tx_file,
                     "try_resolve_checkpoint_path must resolve <dir>/transformer/");
      check::require(Safetensors::try_resolve_checkpoint_path(tx_file) == tx_file,
                     "try_resolve_checkpoint_path must accept regular .safetensors file");
    }

    {
      const fs::path prec_root = root.dir / "root_precedence";
      const fs::path root_file = prec_root / "model.safetensors";
      write_f32_shard(root_file, {{"root_w", {1.f}}});
      write_f32_shard(prec_root / "backbone" / "model.safetensors", {{"bb_w", {2.f}}});
      const auto tried = Safetensors::try_resolve_checkpoint_path(prec_root);
      check::require(tried.has_value() && *tried == root_file, "root checkpoint must take precedence over backbone/");
    }

    {
      const fs::path empty_dir = root.dir / "empty_dir";
      fs::create_directories(empty_dir);
      check::require(!Safetensors::try_resolve_checkpoint_path(empty_dir).has_value(),
                     "empty dir must return nullopt");
      check::require(!check::error_of([&] { (void)Safetensors::resolve_checkpoint_path(empty_dir); }).empty(),
                     "empty dir resolve_checkpoint_path must throw");

      const fs::path missing = root.dir / "does_not_exist";
      check::require(!Safetensors::try_resolve_checkpoint_path(missing).has_value(),
                     "missing path must return nullopt");
      check::require(!check::error_of([&] { (void)Safetensors::resolve_checkpoint_path(missing); }).empty(),
                     "missing path resolve_checkpoint_path must throw");

      const fs::path readme = root.dir / "README.md";
      check::write_text(readme, "not a checkpoint");
      check::require(!Safetensors::try_resolve_checkpoint_path(readme).has_value(),
                     "non-checkpoint regular file must return nullopt");

      const fs::path ambig = root.dir / "ambiguous";
      check::write_text(ambig / "a.safetensors.index.json", R"({"weight_map":{}})");
      check::write_text(ambig / "b.safetensors.index.json", R"({"weight_map":{}})");
      check::require(!Safetensors::try_resolve_checkpoint_path(ambig).has_value(),
                     "ambiguous index dir must return nullopt");
      const std::string ambig_err = check::error_of([&] { (void)Safetensors::resolve_checkpoint_path(ambig); });
      check::require(ambig_err.find("ambiguous") != std::string::npos,
                     "ambiguous index dir must throw naming ambiguity: " + ambig_err);
    }
  });
}
