#include "models/h3/lora_policy.h"

#include "models/h3/config.h"

#include <string>
#include <utility>

namespace tela::model {
namespace {

constexpr int k_inner = heads * head_dim;

struct TopAlias {
  std::string_view diffusers;
  std::string_view canonical;
};

constexpr TopAlias k_top_linear_aliases[] = {
    {"context_embedder", "condition_proj"},
    {"proj_in", "video_patch_proj"},
    {"audio_proj_in", "audio_patch_proj"},
    {"norm_out.linear", "final_layer.adaln_proj.linear"},
    {"proj_out", "final_layer.video_out"},
    {"audio_proj_out", "final_layer.audio_out"},
};

struct BlockTailMap {
  std::string_view diffusers;
  std::string_view canonical;
  int row_offset;
  bool swap;
  bool overlay_one_to_one;
};

constexpr BlockTailMap k_block_linear_tails[] = {
    {".attn.to_qkv", ".attn.qkv_proj", 0, false, true},
    {".attn.to_q", ".attn.qkv_proj", 0, false, false},
    {".attn.to_k", ".attn.qkv_proj", k_inner, false, false},
    {".attn.to_v", ".attn.qkv_proj", 2 * k_inner, false, false},
    {".attn.to_out.0", ".attn.out_proj", 0, false, true},
    {".ff.net.0.proj", ".mlp.fc1", 0, true, true},
    {".ff.net.2", ".mlp.fc2", 0, false, true},
    {".adaln_proj.linear", ".adaln_proj.linear", 0, false, true},
    {".norm1.linear", ".adaln_proj.linear", 0, false, true},
};

bool is_h3_dial_tensor(std::string_view name) noexcept {
  return name.find("dials_shift") != std::string_view::npos || name == k_dial_bias_names[0] ||
         name == k_dial_bias_names[1] || name.ends_with(".condition_proj.diff_b");
}

bool is_dit_overlay_tensor_name(std::string_view name) noexcept {
  if (name.starts_with("dwd_") || is_h3_dial_tensor(name) || lora::parse_adapter_key(name).has_value()) return false;
  const std::string_view bare = lora::strip_prefixes(name);
  if (bare == "adaln_t_table" || bare == "rope.inv_freq" || bare == "time_embedder.table") return true;
  static constexpr std::string_view k_prefixes[] = {
      "blocks.", "token_refiner.", "final_layer.", "video_patch_proj.", "audio_patch_proj.",
      "condition_proj.", "transformer_blocks.", "norm_out.", "proj_out.", "audio_proj_out.",
      "proj_in.", "audio_proj_in.", "context_embedder.",
  };
  for (std::string_view p : k_prefixes)
    if (bare.starts_with(p)) return true;
  return false;
}

template <class Pred>
bool any_tensor_name(const std::filesystem::path& path, Pred&& pred) {
  if (path.empty() || !std::filesystem::exists(path)) return false;
  try {
    const Safetensors st(path);
    for (const std::string& name : st.names())
      if (pred(std::string_view(name))) return true;
  } catch (...) {}
  return false;
}

std::optional<lora::Alias> policy_alias(const void*, std::string_view raw_key) { return h3_lora_alias(raw_key); }
bool policy_overlay(const void*, std::string_view name) { return is_h3_overlay_tensor(name); }
bool policy_external(const void*, std::string_view name) { return is_h3_basis_tensor(name); }

}

std::optional<lora::Alias> h3_lora_alias(std::string_view raw_key) {
  std::string_view bare = lora::strip_prefixes(raw_key);
  bool under = false;
  for (std::string_view pfx : {"lora_unet_", "lycoris_", "lora_transformer_"}) {
    if (bare.starts_with(pfx)) {
      bare.remove_prefix(pfx.size());
      under = true;
      break;
    }
  }
  for (const TopAlias& a : k_top_linear_aliases)
    if (lora::eq_sep(bare, a.diffusers, under)) return lora::Alias{std::string(a.canonical), 0, false};

  const char sep = under ? '_' : '.';
  const std::string_view blk_pfx = under ? "transformer_blocks_" : "transformer_blocks.";
  const std::string_view ref_pfx = under ? "token_refiner_refiner_blocks_" : "token_refiner.refiner_blocks.";
  std::string_view out_prefix, rest;
  if (bare.starts_with(blk_pfx)) {
    out_prefix = "blocks.";
    rest = bare.substr(blk_pfx.size());
  } else if (bare.starts_with(ref_pfx)) {
    out_prefix = "token_refiner.blocks.";
    rest = bare.substr(ref_pfx.size());
  } else {
    return std::nullopt;
  }

  const std::size_t dot = rest.find(sep);
  if (dot == std::string_view::npos || dot == 0) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot), tail = rest.substr(dot);
  for (const BlockTailMap& t : k_block_linear_tails) {
    if (!lora::eq_sep(tail, t.diffusers, under)) continue;
    std::string target;
    target.reserve(out_prefix.size() + idx.size() + t.canonical.size());
    target.append(out_prefix).append(idx).append(t.canonical);
    return lora::Alias{std::move(target), t.row_offset, t.swap};
  }
  return std::nullopt;
}

std::optional<OverlayAliasMatch> resolve_h3_overlay_name(const Safetensors& overlay, std::string_view overlay_root,
                                                         std::string_view rel_name) {
  auto check = [&](std::string_view cand, bool swap) -> std::optional<OverlayAliasMatch> {
    std::string full;
    full.reserve(overlay_root.size() + cand.size());
    full.append(overlay_root).append(cand);
    if (overlay.has(full)) return OverlayAliasMatch{std::move(full), swap};
    return std::nullopt;
  };
  if (auto hit = check(rel_name, false)) return hit;

  for (const TopAlias& a : k_top_linear_aliases) {
    for (std::string_view sfx : {".weight", ".bias"}) {
      if (rel_name.size() == a.canonical.size() + sfx.size() && rel_name.starts_with(a.canonical) &&
          rel_name.ends_with(sfx)) {
        if (auto hit = check(std::string(a.diffusers) + std::string(sfx), false)) return hit;
      }
    }
  }
  static constexpr std::pair<std::string_view, std::string_view> k_extra_top[] = {
      {"adaln_t_table", "time_embedder.table"},
      {"final_layer.norm.weight", "norm_out.norm.weight"},
      {"final_layer.adaln_proj.linear.bias", "norm_out.folded_bias"},
  };
  for (const auto& [canonical, alias] : k_extra_top)
    if (rel_name == canonical)
      if (auto hit = check(alias, false)) return hit;

  std::string_view diff_prefix, rest;
  if (rel_name.starts_with("blocks.")) {
    diff_prefix = "transformer_blocks.";
    rest = rel_name.substr(std::string_view("blocks.").size());
  } else if (rel_name.starts_with("token_refiner.blocks.")) {
    diff_prefix = "token_refiner.refiner_blocks.";
    rest = rel_name.substr(std::string_view("token_refiner.blocks.").size());
  } else {
    return std::nullopt;
  }

  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot), tail = rest.substr(dot);
  auto try_block = [&](std::string_view mapped_tail, bool swap) -> std::optional<OverlayAliasMatch> {
    std::string alias;
    alias.reserve(diff_prefix.size() + idx.size() + mapped_tail.size());
    alias.append(diff_prefix).append(idx).append(mapped_tail);
    return check(alias, swap);
  };

  for (const BlockTailMap& t : k_block_linear_tails) {
    if (!t.overlay_one_to_one) continue;
    for (std::string_view sfx : {".weight", ".bias"}) {
      if (tail.size() == t.canonical.size() + sfx.size() && tail.starts_with(t.canonical) && tail.ends_with(sfx)) {
        if (auto hit = try_block(std::string(t.diffusers) + std::string(sfx), t.swap)) return hit;
      }
    }
  }
  static constexpr std::pair<std::string_view, std::string_view> k_extra_block[] = {
      {".norm1.weight", ".norm1.weight"},
      {".norm2.weight", ".norm2.weight"},
      {".adaln_proj.linear.bias", ".adaln_proj.folded_bias"},
      {".attn.q_norm.weight", ".attn.norm_q.weight"},
      {".attn.k_norm.weight", ".attn.norm_k.weight"},
  };
  for (const auto& [canonical, alias] : k_extra_block)
    if (tail == canonical)
      if (auto hit = try_block(alias, false)) return hit;
  return std::nullopt;
}

bool is_h3_overlay_tensor(std::string_view tensor_name) {
  return tensor_name.starts_with("dwd_") || is_dit_overlay_tensor_name(tensor_name);
}

bool is_h3_basis_tensor(std::string_view tensor_name) noexcept {
  const auto pk = lora::parse_adapter_key(tensor_name);
  if (!pk) return false;
  std::string_view bare = lora::strip_prefixes(pk->stem);
  if (bare == k_video_basis_stem || bare == k_audio_basis_stem) return true;
  if (pk->role == lora::KeyRole::alpha) {
    if (const std::size_t dot = bare.rfind('.'); dot != std::string_view::npos) {
      bare = bare.substr(0, dot);
      return bare == k_video_basis_stem || bare == k_audio_basis_stem;
    }
  }
  return false;
}

std::string_view policy_unmatched_hint(const void*, std::string_view name) {
  return is_h3_dial_tensor(name) ? "a MiniMax-H3 dial tensor; pass this file to --dial instead of --lora" : "";
}

lora::KeyOps lora_policy() noexcept {
  return {nullptr, &policy_alias, &policy_overlay, &policy_external, &policy_unmatched_hint};
}

bool has_dit_overlay_tensors(const std::filesystem::path& path) {
  return any_tensor_name(path, is_dit_overlay_tensor_name);
}

bool has_dit_adapter_tensors(const std::filesystem::path& path) {
  return any_tensor_name(path, [](std::string_view name) {
    return is_dit_overlay_tensor_name(name) || (!name.starts_with("dwd_") && lora::parse_adapter_key(name).has_value());
  });
}

bool has_h3_basis_head(const std::filesystem::path& path) {
  return any_tensor_name(path, is_h3_basis_tensor);
}

}
