#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/lora_policy.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"
#include <unordered_set>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace tela;

namespace {

template <class T>
TensorView view_of(Dtype dtype, std::vector<std::int64_t> shape, const std::vector<T>& data) {
  return {.dtype = dtype,
          .shape = std::move(shape),
          .data = reinterpret_cast<const std::byte*>(data.data()),
          .bytes = data.size() * sizeof(T)};
}

}

int main() {
  return check::run("model_pih3_adapter", [] {
    const std::vector<lora::Linear> linears = model::linears();

    constexpr int rank = 8;
    constexpr int out_rows = 5376, out_cols = 7168;
    std::vector<__half> lora_a(std::size_t(rank) * out_cols, __float2half(0.25f));
    std::vector<__half> lora_b(std::size_t(out_rows) * rank, __float2half(-0.5f));
    std::vector<__half> adaln_w(16, __float2half(1.0f));
    std::vector<float> dummy_f32(16, 0.5f);
    std::vector<std::int8_t> dummy_i8(16, 1);
    std::vector<std::uint8_t> dummy_u8(16, 0);

    const std::filesystem::path synth = check::scratch("pih3_adapter_synth.safetensors");
    using Tensors = std::vector<std::pair<std::string, TensorView>>;
    const Tensors synth_tensors{
        {"blocks.0.attn.out_proj.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
        {"blocks.0.attn.out_proj.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
        {"blocks.0.adaln_proj.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.46.adaln_proj.linear.bias", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.46.attn.out_proj.weight", view_of(Dtype::i8, {16}, dummy_i8)},
        {"blocks.46.attn.out_proj.weight_scale", view_of(Dtype::f32, {16}, dummy_f32)},
        {"blocks.46.attn.out_proj.comfy_quant", view_of(Dtype::u8, {16}, dummy_u8)},
        {"final_layer.norm.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"final_layer.video_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"final_layer.audio_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
        {"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)},
        {"dwd_pixel_refiner.register_tokens", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.0.norm1.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"video_patch_proj.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"adaln_t_table", view_of(Dtype::f16, {16}, adaln_w)},
    };
    write_safetensors(synth, synth_tensors);

    const Safetensors st(synth);
    check::require(st.has("blocks.0.attn.out_proj.lora_A.weight"), "Safetensors::has finds existing key");
    check::require(!st.has("does_not_exist"), "Safetensors::has rejects missing key");

    const lora::Stack stack = lora::open(std::vector<lora::File>{{synth, 1.f, lora::Apply::fold}}, linears, model::lora_policy());
    const std::size_t expected_bytes =
        ((std::size_t(rank) * out_cols * 2 + 255) & ~std::size_t(255)) +
        ((std::size_t(out_rows) * rank * 2 + 255) & ~std::size_t(255));
    check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") == expected_bytes,
                   "bare blocks.0 F16 LoRA maps to diffusion_model.blocks.0 with exact byte size");
    check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.46.attn.out_proj") == 0,
                   "full-rank block 46 override has 0 LoRA factor bytes");
    std::filesystem::remove(synth);

    const std::filesystem::path bad = check::scratch("pih3_adapter_bad.safetensors");
    const Tensors bad_tensors{{"totally_foreign_tensor.weight", view_of(Dtype::f16, {16}, adaln_w)}};
    write_safetensors(bad, bad_tensors);
    const std::string err = check::error_of([&] { lora::open(std::vector<lora::File>{{bad, 1.f}}, linears, model::lora_policy()); });
    std::filesystem::remove(bad);
    check::require(err.find("totally_foreign_tensor.weight") != std::string::npos,
                   "foreign non-adapter tensor must still be refused, got: " + err);

    const std::vector<std::string_view> p8{"sampler=piflow", "steps=8", "shift=12/3"};
    const model::Options opts = model::parse(p8);
    check::require(opts.steps == 8 && opts.pack.knots.empty() && opts.pack.shift_video == 12.f,
                   "steps=8 sets options.steps and clears explicit knots");
    const std::vector<float> s8 = model::shifted_schedule(8, 12.f);
    check::require(s8.size() == 9 && std::fabs(s8.front() - 1.f) < 1e-5f && s8.back() == 0.f,
                   "piflow_sigmas(8, 12) has 9 monotonically decreasing knots ending at 0");
    check::require(!check::error_of([] { (void)model::shifted_schedule(4, 1e9f); }).empty(),
                   "piflow_sigmas rejects non-monotonic collapsed schedule");

    {
      const std::filesystem::path meta_st = check::scratch("pih3_meta_f32.safetensors");
      const std::vector<float> a_f32(std::size_t(rank) * out_cols, 0.1f), b_f32(std::size_t(out_rows) * rank, 0.1f);
      const Tensors meta_tensors{
          {"model.diffusion_model.blocks.0.attn.out_proj.lora_A.weight", view_of(Dtype::f32, {rank, out_cols}, a_f32)},
          {"model.diffusion_model.blocks.0.attn.out_proj.lora_B.weight", view_of(Dtype::f32, {out_rows, rank}, b_f32)}};
      const std::vector<std::pair<std::string, std::string>> meta{{"lora_alpha", "16"}};
      write_safetensors(meta_st, meta_tensors, meta);

      const Safetensors ms(meta_st);
      check::require(ms.metadata().at("lora_alpha") == "16", "Safetensors::metadata exposes __metadata__");
      const lora::Stack f32_stack = lora::open(std::vector<lora::File>{{meta_st, 1.f, lora::Apply::fold}}, linears, model::lora_policy());
      check::require(lora::factor_bytes(f32_stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                         expected_bytes,
                     "model.diffusion_model F32 LoRA converts to BF16 factor bytes");
      std::filesystem::remove(meta_st);
    }

    {
      const std::filesystem::path preset = check::scratch("stale_knots.preset");
      std::ofstream pf(preset);
      pf << "sampler=lcm\nknots=1,0.5,0\n";
      pf.close();
      const std::string p_arg = "preset=" + preset.string();
      const auto switched = model::parse(std::vector<std::string_view>{p_arg, "sampler=piflow"});
      check::require(switched.pack.knots.empty(), "sampler= clears stale preset knots");
      const auto shifted = model::parse(std::vector<std::string_view>{p_arg, "shift=10/2"});
      check::require(shifted.pack.knots.empty(), "shift= clears stale preset knots");
      const auto kept = model::parse(std::vector<std::string_view>{p_arg, "knots=1,0.4,0", "shift=10/2"});
      check::require(kept.pack.knots.size() == 3, "explicit knots= in same batch survives shift=");
      const auto piflow_custom = model::parse(
          std::vector<std::string_view>{"sampler=piflow", "knots=0.99654,0.97188,0.91634,0.74295,0.0"});
      check::require(piflow_custom.pack.sampler == model::Sampler::piflow &&
                         piflow_custom.pack.knots.size() == 5 &&
                         std::fabs(piflow_custom.pack.knots[0] - 0.99654f) < 1e-5f,
                     "sampler=piflow preserves explicit knots=");
      std::filesystem::remove(preset);
    }

    {
      const std::filesystem::path diff_vae = check::scratch("pih3_1_5_vae_synth.safetensors");
      const std::filesystem::path plain_lora = check::scratch("plain_lora_only.safetensors");
      const std::filesystem::path dwd_only = check::scratch("dwd_head_only.safetensors");
      const std::filesystem::path comfy_dwd = check::scratch("comfy_dwd_synth.safetensors");
      Tensors diff_t{
          {"transformer_blocks.0.attn.to_out.0.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
          {"transformer_blocks.0.attn.to_out.0.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
          {"norm_out.norm.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"norm_out.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"norm_out.linear.bias", view_of(Dtype::f16, {16}, adaln_w)},
          {"proj_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"proj_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
          {"audio_proj_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"audio_proj_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
          {"transformer_blocks.48.ff.net.0.proj.weight", view_of(Dtype::f16, {16}, adaln_w)},
      };
      for (int i = 0; i < model::block_count; ++i)
        diff_t.push_back({"transformer_blocks." + std::to_string(i) + ".adaln_proj.linear.weight",
                          view_of(Dtype::f16, {16}, adaln_w)});
      write_safetensors(diff_vae, diff_t);

      write_safetensors(plain_lora, Tensors{
                                        {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
                                         view_of(Dtype::f16, {rank, out_cols}, lora_a)},
                                        {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
                                         view_of(Dtype::f16, {out_rows, rank}, lora_b)},
                                    });
      write_safetensors(dwd_only, Tensors{{"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)}});
      write_safetensors(comfy_dwd, Tensors{
                                       {"blocks.0.attn.out_proj.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
                                       {"blocks.0.attn.out_proj.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
                                       {"blocks.0.adaln_proj.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
                                       {"final_layer.video_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
                                       {"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)},
                                   });

      const lora::Stack diff_stack = lora::open(std::vector<lora::File>{{diff_vae, 1.f, lora::Apply::fold}}, linears, model::lora_policy());
      check::require(lora::factor_bytes(diff_stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                         expected_bytes,
                     "Diffusers pi-H3 Video VAE adapter opens cleanly and maps block 0 out_proj LoRA");

      const Safetensors diff_st(diff_vae);
      const std::string_view root = model::detail::detect_overlay_root(diff_st);
      check::require(root.empty(), "bare Diffusers adapter has empty overlay_root");
      const std::pair<std::string_view, std::string_view> head_expected[] = {
          {"final_layer.norm.weight", "norm_out.norm.weight"},
          {"final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"},
          {"final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"},
          {"final_layer.video_out.weight", "proj_out.weight"},
          {"final_layer.video_out.bias", "proj_out.bias"},
          {"final_layer.audio_out.weight", "audio_proj_out.weight"},
          {"final_layer.audio_out.bias", "audio_proj_out.bias"},
      };
      for (const auto& [canonical, want] : head_expected) {
        const auto m = model::detail::resolve_overlay_name(diff_st, root, canonical);
        check::require(m.has_value() && m->name == want && !m->swap_row_halves,
                       "Diffusers head overlay maps " + std::string(canonical) + " -> " + std::string(want));
      }
      for (int i = 0; i < model::block_count; ++i) {
        const auto m = model::detail::resolve_overlay_name(
            diff_st, root, "blocks." + std::to_string(i) + ".adaln_proj.linear.weight");
        check::require(m.has_value() &&
                           m->name == "transformer_blocks." + std::to_string(i) + ".adaln_proj.linear.weight" &&
                           !m->swap_row_halves,
                       "Diffusers block adaln_proj resolves for block " + std::to_string(i));
      }
      const auto fc1_ov = model::detail::resolve_overlay_name(diff_st, root, "blocks.48.mlp.fc1.weight");
      check::require(fc1_ov.has_value() && fc1_ov->name == "transformer_blocks.48.ff.net.0.proj.weight" &&
                         fc1_ov->swap_row_halves,
                     "Diffusers full-weight ff.net.0.proj overlay flags swap_row_halves");

      std::unordered_set<std::string> synth_non_lora;
      for (const auto& [canonical, _] : head_expected) {
        const auto m = model::detail::resolve_overlay_name(diff_st, root, canonical);
        check::require(m.has_value(), "synthetic completeness head: " + std::string(canonical));
        synth_non_lora.insert(m->name);
      }
      for (int i = 0; i < model::block_count; ++i) {
        const auto m = model::detail::resolve_overlay_name(
            diff_st, root, "blocks." + std::to_string(i) + ".adaln_proj.linear.weight");
        check::require(m.has_value(), "synthetic completeness block adaln_proj");
        synth_non_lora.insert(m->name);
      }
      synth_non_lora.insert(fc1_ov->name);
      std::size_t synth_actual_non_lora = 0;
      for (const std::string& n : diff_st.names())
        if (n.find(".lora_") == std::string::npos) ++synth_actual_non_lora;
      check::require(synth_non_lora.size() == 58 && synth_non_lora.size() == synth_actual_non_lora,
                     "all 58 synthetic non-LoRA adapter tensors must resolve with zero ignored");

      check::require(model::has_dit_overlay_tensors(diff_vae), "Diffusers pi-H3 adapter detected as DiT overlay");
      check::require(model::has_dit_overlay_tensors(comfy_dwd), "ComfyUI DWD adapter detected as DiT overlay");
      check::require(!model::has_dit_overlay_tensors(plain_lora), "normal LoRA must NOT trigger DiT overlay");
      check::require(!model::has_dit_overlay_tensors(dwd_only), "dwd-only head must NOT trigger DiT overlay");

      model::Options vae_opts;
      vae_opts.loras = {{plain_lora, 0.8f, lora::Apply::branch}, {diff_vae, 1.f, lora::Apply::fold}};
      check::require(model::resolve_adapter_overlay(vae_opts) == diff_vae,
                     "--lora pi-H3 adapter resolves adapter_overlay in Video VAE mode");

      model::Options dwd_via_lora;
      dwd_via_lora.loras = {{comfy_dwd, 1.f, lora::Apply::fold}};
      check::require(model::resolve_adapter_overlay(dwd_via_lora) == comfy_dwd,
                     "--lora DWD adapter resolves adapter_overlay without enabling dwd_head");

      model::Options same_both;
      same_both.dwd_adapter = comfy_dwd;
      same_both.loras = {{comfy_dwd, 1.f, lora::Apply::fold}};
      check::require(model::resolve_adapter_overlay(same_both) == comfy_dwd,
                     "same file in --dwd-adapter and --lora does not conflict");

      model::Options branch_err;
      branch_err.loras = {{diff_vae, 1.f, lora::Apply::branch}};
      check::require(!check::error_of([&] { (void)model::resolve_adapter_overlay(branch_err); }).empty(),
                     ":branch LoRA with DiT overlay must throw");

      model::Options conflict_err;
      conflict_err.loras = {{diff_vae, 1.f, lora::Apply::fold}, {comfy_dwd, 1.f, lora::Apply::fold}};
      check::require(check::error_of([&] { (void)model::resolve_adapter_overlay(conflict_err); })
                             .find("conflicting") != std::string::npos,
                     "multiple distinct DiT overlay files must throw");

      std::filesystem::remove(diff_vae);
      std::filesystem::remove(plain_lora);
      std::filesystem::remove(dwd_only);
      std::filesystem::remove(comfy_dwd);
    }
  });
}
