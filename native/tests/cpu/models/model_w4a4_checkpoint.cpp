#include "common/test_support.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "tela/engine.h"
#include "tela/version.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

namespace {

void write_tiny_st(const fs::path& p, const std::vector<std::string>& names) {
  std::vector<float> buf(4, 1.f);
  std::vector<std::pair<std::string, TensorView>> entries;
  for (const std::string& name : names) {
    entries.push_back({name, TensorView{.dtype = Dtype::f32, .shape = {4},
                                        .data = reinterpret_cast<const std::byte*>(buf.data()), .bytes = 16}});
  }
  write_safetensors(p, entries);
}

}  // namespace

int main() {
  return check::run("model_w4a4_checkpoint", [] {
    check::ScratchDir tmp("w4a4_ckpt");

    {
      const fs::path p = tmp.dir / "base.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight"});
      const Safetensors st(p);
      require(!model::has_w4a4_blocks(st), "base checkpoint must not report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "base checkpoint must not report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "sidecar.safetensors";
      write_tiny_st(p, {"blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.w_scale"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "sidecar must report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "sidecar must NOT report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "self_unprefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight", "blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained unprefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained unprefixed must report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "self_prefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained prefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained prefixed must report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "streamed_self.safetensors";
      const std::vector<float> adaln = {1.5f, -2.5f, 3.25f, 4.75f};
      const std::vector<std::uint16_t> norm_bf16 = {0x3f80u, 0x4000u};
      const std::vector<std::uint16_t> cond_bf16 = {0x3f80u, 0xbf80u, 0x4000u, 0xc000u};
      const int n = 8, k = 256, r = 32, g = 256;
      std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2), 0x3Au);
      std::vector<std::uint16_t> ws(std::size_t(n) * (k / g), 0x3C00u);
      std::vector<std::uint16_t> lu(std::size_t(n) * r, 0x3F80u);
      std::vector<std::uint16_t> ld(std::size_t(r) * k, 0xBF80u);
      std::vector<std::uint16_t> sm(std::size_t(k), 0x3F80u);
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, adaln.size() * sizeof(float)},
          {"model.diffusion_model.token_refiner.final_norm.weight", "BF16", {2}, norm_bf16.size() * 2},
          {"model.diffusion_model.condition_proj.weight", "BF16", {2, 2}, cond_bf16.size() * 2},
          {"blocks.0.attn.qkv_proj.q_weight", "U8", {n, k / 2}, qw.size()},
          {"blocks.0.attn.qkv_proj.w_scale", "F16", {n, k / g}, ws.size() * 2},
          {"blocks.0.attn.qkv_proj.lora_up", "BF16", {n, r}, lu.size() * 2},
          {"blocks.0.attn.qkv_proj.lora_down", "BF16", {r, k}, ld.size() * 2},
          {"blocks.0.attn.qkv_proj.smooth", "BF16", {k}, sm.size() * 2},
      };
      const std::vector<std::pair<std::string, std::string>> meta_in = {
          {"format", "tela_w4a4_v1"}, {"self_contained", "true"}, {"group_size", "256"}, {"rank", "32"},
      };
      SafetensorsStreamWriter writer(p, specs, meta_in);
      writer.write_host(adaln.data(), adaln.size() * sizeof(float));
      writer.write_host(norm_bf16.data(), norm_bf16.size() * 2);
      writer.write_host(cond_bf16.data(), cond_bf16.size() * 2);
      writer.write_host(qw.data(), qw.size());
      writer.write_host(ws.data(), ws.size() * 2);
      writer.write_host(lu.data(), lu.size() * 2);
      writer.write_host(ld.data(), ld.size() * 2);
      writer.write_host(sm.data(), sm.size() * 2);
      writer.finish();

      const Safetensors st(p);
      require(model::is_self_contained_w4a4(st), "SafetensorsStreamWriter output must be detected as self-contained W4A4");
      const auto& meta = st.metadata();
      require(meta.at("format") == "tela_w4a4_v1", "metadata format mismatch");
      require(meta.at("self_contained") == "true", "metadata self_contained mismatch");
      require(meta.at("group_size") == "256", "metadata group_size mismatch");
      require(meta.at("rank") == "32", "metadata rank mismatch");

      const TensorView& v_ad = st.at("model.diffusion_model.adaln_t_table");
      require(v_ad.bytes == adaln.size() * sizeof(float) && std::memcmp(v_ad.data, adaln.data(), v_ad.bytes) == 0,
              "adaln_t_table bytes mismatch");
      const TensorView& v_qw = st.at("blocks.0.attn.qkv_proj.q_weight");
      require(v_qw.bytes == qw.size() && std::memcmp(v_qw.data, qw.data(), v_qw.bytes) == 0,
              "q_weight bytes mismatch");
    }

    {
      const fs::path p = tmp.dir / "truncated.safetensors";
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, 16},
      };
      const std::string err = error_of([&] {
        SafetensorsStreamWriter writer(p, specs);
        writer.finish();
      });
      require(err.find("byte count mismatch") != std::string::npos, "expected byte count mismatch error, got: " + err);
      require(!fs::exists(p), "failed finish() must not publish truncated file");
    }

    {
      require(model::parse_keep_int8_blocks("") == 0, "empty keep_int8_blocks must return 0");
      require(model::parse_keep_int8_blocks("none") == 0, "none keep_int8_blocks must return 0");
      require(model::parse_keep_int8_blocks("off") == 0, "off keep_int8_blocks must return 0");

      const std::uint64_t mask = model::parse_keep_int8_blocks("1,31-37,49");
      const std::uint64_t expected = (std::uint64_t(1) << 1) | (std::uint64_t(0x7Fu) << 31) | (std::uint64_t(1) << 49);
      require(mask == expected, "keep_int8_blocks bitmask mismatch");
      require(model::format_keep_int8_blocks(mask) == "1,31-37,49", "keep_int8_blocks round-trip format mismatch");
      require(model::parse_keep_int8_blocks("0,2..4") ==
                  ((std::uint64_t(1) << 0) | (std::uint64_t(1) << 2) | (std::uint64_t(1) << 3) | (std::uint64_t(1) << 4)),
              "keep_int8_blocks dot-range mismatch");

      for (const char* bad : {"-1", "50", "37-31", "1,,2", ",1", "1,", "abc", "1-2-3"}) {
        require(!error_of([&] { (void)model::parse_keep_int8_blocks(bad); }).empty(),
                std::string("invalid keep_int8_blocks '") + bad + "' must throw");
      }
    }

    {
      const fs::path p = tmp.dir / "mixed_block0_int8_w4a4.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.comfy_quant",
                        "blocks.1.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st) && model::is_self_contained_w4a4(st),
              "mixed W4A4 checkpoint with block 0 in INT8 must still detect W4A4");
      require(!model::has_nvfp4_blocks(st), "mixed W4A4 must not report NVFP4");
    }

    {
      const fs::path p = tmp.dir / "mixed_block0_int8_nvfp4.safetensors";
      std::vector<float> dummy(4, 1.f);
      std::vector<std::uint8_t> u8w(16, 0x21u);
      std::vector<std::uint8_t> sf(2, 0x38u);
      float s2 = 1.0f;
      std::vector<std::pair<std::string, TensorView>> entries = {
          {"model.diffusion_model.adaln_t_table",
           {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
          {"model.diffusion_model.token_refiner.final_norm.weight",
           {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
          {"model.diffusion_model.condition_proj.weight",
           {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {Dtype::i8, {1, 16}, reinterpret_cast<const std::byte*>(u8w.data()), u8w.size()}},
          {"model.diffusion_model.blocks.1.attn.qkv_proj.weight",
           {Dtype::u8, {1, 16}, reinterpret_cast<const std::byte*>(u8w.data()), u8w.size()}},
          {"model.diffusion_model.blocks.1.attn.qkv_proj.weight_scale",
           {Dtype::f8_e4m3, {1, 2}, reinterpret_cast<const std::byte*>(sf.data()), sf.size()}},
          {"model.diffusion_model.blocks.1.attn.qkv_proj.weight_scale_2",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&s2), sizeof(s2)}},
      };
      write_safetensors(p, entries);
      const Safetensors st(p);
      require(model::has_nvfp4_blocks(st) && model::is_self_contained_nvfp4(st),
              "mixed NVFP4 checkpoint with block 0 in INT8 must still detect NVFP4");
      require(!model::has_w4a4_blocks(st), "mixed NVFP4 must not report W4A4");
    }

    {
      int idx = 0;
      auto roundtrip = [&](const model::detail::QuantMetadataInput& in) {
        const auto meta_vec = model::detail::build_metadata(in);
        const fs::path p = tmp.dir / ("meta_rt_" + std::to_string(idx++) + ".safetensors");
        std::vector<float> buf(4, 1.f);
        std::vector<std::pair<std::string, TensorView>> entries = {
            {"probe", {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(buf.data()), 16}}};
        write_safetensors(p, entries, meta_vec);
        const Safetensors st(p);
        const auto& m = st.metadata();
        require(m.size() == meta_vec.size(), "build_metadata must not emit duplicate keys");
        require(m.at("tela.schema") == "1", "tela.schema must be 1");
        require(m.at("tela.version") == TELA_VERSION, "tela.version must match TELA_VERSION");
        require(m.at("tela.family") == "h3", "tela.family must be h3");
        require(m.at("tela.role") == "dit", "tela.role must be dit");
        require(m.at("tela.arch.blocks") == std::to_string(model::block_count), "tela.arch.blocks");
        require(m.at("tela.arch.hidden") == std::to_string(model::hidden), "tela.arch.hidden");
        require(m.at("tela.arch.heads") == std::to_string(model::heads), "tela.arch.heads");
        require(m.at("tela.arch.head_dim") == std::to_string(model::head_dim), "tela.arch.head_dim");
        require(m.at("tela.arch.ffn") == std::to_string(model::ffn), "tela.arch.ffn");
        require(m.at("tela.arch.latent_channels") == std::to_string(model::latent_channels),
                "tela.arch.latent_channels");
        require(!m.contains("tela.quant.svd_rank"), "must not emit redundant tela.quant.svd_rank");
        require(m.at("tela.quant.format") == m.at("format"), "format agrees");
        require(m.at("tela.quant.hadamard") == m.at("hadamard"), "hadamard agrees");
        require(m.at("tela.quant.self_contained") == (in.self_contained ? "true" : "false"),
                "tela.quant.self_contained");
        if (in.use_hess) {
          require(m.at("av_lambda") == m.at("tela.quant.av_lambda"), "av_lambda agrees");
          require(m.at("act_scales") == "hessian_av" && m.at("tela.quant.act_scales") == "hessian_av",
                  "hessian act_scales agrees");
        } else {
          require(!m.contains("av_lambda") && !m.contains("tela.quant.av_lambda"), "av_lambda omitted without hess");
        }
        if (in.keep_int8_mask != 0) {
          require(m.at("keep_int8_blocks") == m.at("tela.quant.keep_int8_blocks") &&
                      m.at("keep_int8_blocks") == model::format_keep_int8_blocks(in.keep_int8_mask),
                  "keep_int8_blocks agrees");
        } else {
          require(!m.contains("keep_int8_blocks") && !m.contains("tela.quant.keep_int8_blocks"),
                  "keep_int8_blocks omitted when mask==0");
        }
        return m;
      };

      const std::uint64_t mask_a = model::parse_keep_int8_blocks("0,49");
      for (bool self_c : {false, true}) {
        for (bool use_h : {false, true}) {
          for (bool diag : {false, true}) {
            for (std::uint64_t km : {std::uint64_t(0), mask_a}) {
              model::detail::QuantMetadataInput in{};
              in.format = quant::Format::w4a4;
              in.int4_opts = linear::int4::default_calibrate_options();
              in.int4_opts.diag_gptq = diag;
              in.int4_opts.gamma = diag ? 0.01f : 0.f;
              in.int4_opts.clip_w = (!use_h && !diag) ? 0.92f : 0.f;
              in.group_size = 256;
              in.max_rank = 32;
              in.use_hess = use_h;
              in.av_lambda = 0.25f;
              in.keep_int8_mask = km;
              in.self_contained = self_c;
              in.act_scales_path = use_h ? fs::path{} : fs::path("/tmp/h3-act-scales.safetensors");
              const auto m = roundtrip(in);
              require(m.at("format") == (self_c ? "tela_w4a4_v1" : "h3_svdquant_w4a4_v1"), "int4 format");
              require(m.at("group_size") == m.at("tela.quant.group_size") && m.at("group_size") == "256",
                      "int4 group_size agrees");
              require(m.at("rank") == m.at("tela.quant.rank") && m.at("rank") == "32", "int4 rank agrees");
              require(m.at("calibrator") == m.at("tela.quant.calibrator"), "int4 calibrator agrees");
              require(m.at("clip_w") == m.at("tela.quant.clip_w"), "int4 clip_w agrees");
              require(m.at("damping") == m.at("tela.quant.damping"), "int4 damping agrees");
              require(m.at("diag_gptq") == m.at("tela.quant.diag_gptq"), "int4 diag_gptq agrees");
              require(m.at("gamma") == m.at("tela.quant.gamma"), "int4 gamma agrees");
              require(m.at("iters") == m.at("tela.quant.iters"), "int4 iters agrees");
              require(m.at("smooth_alpha") == m.at("tela.quant.smooth_alpha"), "int4 smooth_alpha agrees");
              require(m.at("smooth_stat") == m.at("tela.quant.smooth_stat"), "int4 smooth_stat agrees");
              require(m.at("symmetric_7") == m.at("tela.quant.symmetric_7"), "int4 symmetric_7 agrees");
              if (self_c) require(m.at("self_contained") == "true", "int4 legacy self_contained present when true");
              else require(!m.contains("self_contained"), "int4 legacy self_contained omitted when false");
              if (use_h) {
                require(m.at("group_actorder") == "true" && m.at("tela.quant.group_actorder") == "true",
                        "int4 group_actorder agrees");
              } else {
                require(!m.contains("group_actorder") && !m.contains("tela.quant.group_actorder"),
                        "int4 group_actorder omitted without hess");
                require(m.at("act_scales") == "h3-act-scales.safetensors" &&
                            m.at("tela.quant.act_scales") == "h3-act-scales.safetensors",
                        "int4 act_scales agrees");
              }
            }
          }
        }
      }

      const std::uint64_t mask_b = model::parse_keep_int8_blocks("1,31-33");
      for (bool self_c : {false, true}) {
        for (bool use_h : {false, true}) {
          for (int had : {0, 16}) {
            for (std::uint64_t km : {std::uint64_t(0), mask_b}) {
              model::detail::QuantMetadataInput in{};
              in.format = quant::Format::nvfp4;
              in.max_rank = 32;
              in.hadamard = had;
              in.use_hess = use_h;
              in.av_lambda = 0.35f;
              in.keep_int8_mask = km;
              in.cal_name = use_h ? "hessian_nvfp4_schur_r32_v2" : "awq_4over6_r32_v2";
              in.self_contained = self_c;
              in.act_scales_path = use_h ? fs::path{} : fs::path("/tmp/h3-act-scales.safetensors");
              in.schema_tag = "nvfp4_v5|blk=16|";
              const auto m = roundtrip(in);
              require(m.at("format") == "nvfp4", "nvfp4 format");
              require(m.at("self_contained") == m.at("tela.quant.self_contained"), "nvfp4 self_contained agrees");
              require(m.at("block_size") == m.at("tela.quant.group_size") && m.at("block_size") == "16",
                      "nvfp4 block_size == tela.quant.group_size");
              require(m.at("scale_dtype") == m.at("tela.quant.scale_dtype") && m.at("scale_dtype") == "F8_E4M3",
                      "nvfp4 scale_dtype agrees");
              require(m.at("svd_rank") == m.at("tela.quant.rank") && m.at("svd_rank") == "32",
                      "nvfp4 svd_rank == tela.quant.rank");
              require(m.at("calibration") == m.at("tela.quant.calibrator") && m.at("calibration") == in.cal_name,
                      "nvfp4 calibration == tela.quant.calibrator");
              require(m.at("cache_tag") == m.at("tela.quant.cache_tag") && m.at("cache_tag") == in.schema_tag,
                      "nvfp4 cache_tag agrees");
              require(m.at("weight_scale_search") == m.at("tela.quant.weight_scale_search") &&
                          m.at("weight_scale_search") == "awq_4over6",
                      "nvfp4 weight_scale_search agrees");
              require(m.at("act_scales") == m.at("tela.quant.act_scales"), "nvfp4 act_scales agrees");
            }
          }
        }
      }
    }
  });
}
