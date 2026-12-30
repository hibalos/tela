#include "models/ideogram4/lora_policy.h"

#include <string>

namespace tela::models::ideogram4 {
namespace {

std::optional<lora::Alias> policy_alias(const void* ctx, std::string_view raw_key) {
  if (!ctx) return std::nullopt;
  return lora_alias(*static_cast<const ArchConfig*>(ctx), raw_key);
}

}

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key) {
  std::string_view bare = lora::strip_prefixes(raw_key);
  bool under = false;
  for (std::string_view pfx : {"lora_unet_", "lycoris_", "lora_transformer_"}) {
    if (bare.starts_with(pfx)) {
      bare.remove_prefix(pfx.size());
      under = true;
      break;
    }
  }

  static constexpr std::string_view k_top_keys[] = {
      "input_proj",      "ref_latent_proj",      "llm_cond_proj",           "t_embedding.mlp_in",
      "t_embedding.mlp_out", "adaln_proj",       "final_layer.linear",      "final_layer.adaln_modulation",
  };
  for (std::string_view k : k_top_keys) {
    if (lora::eq_sep(bare, k, under)) return lora::Alias{std::string(k), 0, false};
  }

  const char sep = under ? '_' : '.';
  const std::string_view blk_pfx = under ? "layers_" : "layers.";
  const std::string_view alt_pfx = under ? "transformer_blocks_" : "transformer_blocks.";
  std::string_view rest;
  if (bare.starts_with(blk_pfx)) rest = bare.substr(blk_pfx.size());
  else if (bare.starts_with(alt_pfx)) rest = bare.substr(alt_pfx.size());
  else return std::nullopt;

  const std::size_t dot = rest.find(sep);
  if (dot == std::string_view::npos || dot == 0) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);

  struct TailMap {
    std::string_view src;
    std::string_view dst;
    int row_offset;
  };
  const TailMap k_tails[] = {
      {".attention.qkv", ".attention.qkv", 0},
      {".attention.qkv.q_slice", ".attention.qkv", 0},
      {".attention.qkv.k_slice", ".attention.qkv", arch.emb_dim},
      {".attention.qkv.v_slice", ".attention.qkv", 2 * arch.emb_dim},
      {".attention.to_q", ".attention.qkv", 0},
      {".attention.to_k", ".attention.qkv", arch.emb_dim},
      {".attention.to_v", ".attention.qkv", 2 * arch.emb_dim},
      {".attention.o", ".attention.o", 0},
      {".attention.to_out.0", ".attention.o", 0},
      {".feed_forward.w13", ".feed_forward.w13", 0},
      {".feed_forward.w1", ".feed_forward.w13", 0},
      {".feed_forward.w3", ".feed_forward.w13", arch.intermediate_size},
      {".feed_forward.w2", ".feed_forward.w2", 0},
      {".adaln_modulation", ".adaln_modulation", 0},
  };
  for (const TailMap& m : k_tails) {
    if (!lora::eq_sep(tail, m.src, under)) continue;
    std::string target;
    target.reserve(7 + idx.size() + m.dst.size());
    target.append("layers.").append(idx).append(m.dst);
    return lora::Alias{std::move(target), m.row_offset, false};
  }
  return std::nullopt;
}

lora::KeyOps lora_policy(const ArchConfig& arch) noexcept {
  return {&arch, &policy_alias, nullptr, nullptr, nullptr};
}

}
