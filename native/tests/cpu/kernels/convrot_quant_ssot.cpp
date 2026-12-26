#include "common/test_support.h"

#include "core/safetensors.h"
#include "models/common/quantize.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

using check::TempDir;

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs)
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  write_safetensors(path, views);
}

TensorBuf u8_buf(std::string name, std::string_view s) {
  std::vector<std::byte> b(s.size());
  std::memcpy(b.data(), s.data(), s.size());
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(s.size())}, std::move(b)};
}

TensorBuf f32_buf(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  std::vector<std::byte> b(vals.size() * sizeof(float));
  std::memcpy(b.data(), vals.data(), b.size());
  return {std::move(name), Dtype::f32, std::move(shape), std::move(b)};
}

void test_convrot_ssot() {
  TempDir td("convrot_ssot");

  {
    const fs::path p = td.dir / "valid_reordered.safetensors";
    write_pack(p, {
                      u8_buf("layer.comfy_quant",
                             R"({"convrot_groupsize": 256, "convrot": true, "format": "int8_tensorwise"})"),
                  });
    const Safetensors st(p);
    quant::verify_convrot_256(st, "layer", 2560);
    require(quant::read_int8_convrot_groupsize(st, "layer", 2560) == 256, "groupsize=256 must return 256");
    require(!error_of([&] { quant::verify_convrot_256(st, "layer", 300); }).empty(), "cols % 256 != 0 must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "layer", 2688); }).empty(),
            "groupsize=256 on cols=2688 must fail");
  }

  {
    const fs::path p = td.dir / "groupsize_variants.safetensors";
    write_pack(
        p,
        {
            u8_buf("gs64.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})"),
            u8_buf("gs16.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16})"),
            u8_buf("no_rot.comfy_quant", R"({"format":"int8_tensorwise","convrot":false})"),
            u8_buf("omit_rot.comfy_quant", R"({"format":"int8_tensorwise"})"),
            u8_buf("bad_gs128.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})"),
            u8_buf("neg_gs.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":-64})"),
            u8_buf("u64max_gs.comfy_quant",
                   R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":18446744073709551615})"),
            u8_buf("u64hi_gs.comfy_quant",
                   R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":9223372036854775872})"),
        });
    const Safetensors st(p);
    require(quant::read_int8_convrot_groupsize(st, "gs64", 2688) == 64, "groupsize=64 on 2688");
    require(quant::read_int8_convrot_groupsize(st, "gs16", 2688) == 16, "groupsize=16 on 2688");
    require(quant::read_int8_convrot_groupsize(st, "no_rot", 2688) == 0, "convrot=false returns 0");
    require(quant::read_int8_convrot_groupsize(st, "omit_rot", 2688) == 0, "omitted convrot returns 0");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "bad_gs128", 256); }).empty(),
            "non-power-of-4 groupsize=128 must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "neg_gs", 2688); }).empty(),
            "negative groupsize must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "u64max_gs", 2688); }).empty(),
            "UINT64_MAX groupsize must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "u64hi_gs", 2688); }).empty(),
            "2^63+64 groupsize must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "gs64", 256); }).empty(),
            "verify_convrot_256 must reject groupsize=64");
  }

  {
    constexpr int k_cols = 2688;
    std::vector<float> x(k_cols), y(k_cols);
    for (int i = 0; i < k_cols; ++i) {
      x[static_cast<std::size_t>(i)] = std::sin(0.13f * float(i) + 0.2f);
      y[static_cast<std::size_t>(i)] = std::cos(0.07f * float(i) - 0.5f);
    }
    double dot_orig = 0.0;
    for (int i = 0; i < k_cols; ++i) dot_orig += double(x[static_cast<std::size_t>(i)]) * double(y[static_cast<std::size_t>(i)]);

    std::vector<float> rx = x, ry = y;
    quant::convrot_inplace(rx.data(), k_cols, 64);
    quant::convrot_inplace(ry.data(), k_cols, 64);
    double dot_rot = 0.0;
    for (int i = 0; i < k_cols; ++i) dot_rot += double(rx[static_cast<std::size_t>(i)]) * double(ry[static_cast<std::size_t>(i)]);
    require(std::fabs(dot_rot - dot_orig) < 1e-3, "H64 must preserve inner product");

    quant::convrot_inplace(rx.data(), k_cols, 64);
    float max_inv_err = 0.0f;
    for (int i = 0; i < k_cols; ++i) max_inv_err = std::max(max_inv_err, std::fabs(rx[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(i)]));
    require(max_inv_err < 1e-5f, "H64 must be an involution");

    require(!error_of([&] { quant::convrot_inplace(nullptr, 64, 64); }).empty(), "null x must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 64, 8); }).empty(), "group_size=8 must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 256, 128); }).empty(), "group_size=128 must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 100, 64); }).empty(), "indivisible cols must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 0, 64); }).empty(), "zero cols must throw");
  }

  {
    const fs::path p = td.dir / "bad_variants.safetensors";
    write_pack(
        p,
        {
            u8_buf("w4a8.comfy_quant", R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256})"),
            u8_buf("no_rot.comfy_quant", R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})"),
            u8_buf("bad_gs.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})"),
            u8_buf("bad_json.comfy_quant", "{not json"),
            u8_buf("huge.comfy_quant", std::string(5000, ' ')),
        });
    const Safetensors st(p);
    const std::string w4a8_err = error_of([&] { quant::verify_convrot_256(st, "w4a8", 256); });
    require(w4a8_err.find("asym_w4a8_int8") != std::string::npos, "asym_w4a8_int8 must produce explicit error");
    require(!error_of([&] { quant::verify_convrot_256(st, "no_rot", 256); }).empty(), "convrot=false must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "bad_gs", 256); }).empty(), "groupsize=128 must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "bad_json", 256); }).empty(), "invalid JSON must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "huge", 256); }).empty(), ">4096 bytes must fail");
  }

  {
    const fs::path p = td.dir / "scales.safetensors";
    constexpr int k_d = 4;
    write_pack(
        p, {
               f32_buf("s0.weight_scale", {}, {0.25f}),
               f32_buf("s1.weight_scale", {1}, {0.5f}),
               f32_buf("s11.weight_scale", {1, 1}, {0.75f}),
               f32_buf("r1d.weight_scale", {k_d}, {0.1f, 0.2f, 0.3f, 0.4f}),
               f32_buf("r2d.weight_scale", {k_d, 1}, {1.1f, 1.2f, 1.3f, 1.4f}),
               f32_buf("bad_zero.weight_scale", {1}, {0.0f}),
               f32_buf("bad_neg.weight_scale", {k_d, 1}, {1.0f, -0.5f, 1.0f, 1.0f}),
               f32_buf("bad_nan.weight_scale", {1}, {std::numeric_limits<float>::quiet_NaN()}),
               f32_buf("bad_inf.weight_scale", {1}, {std::numeric_limits<float>::infinity()}),
           });
    const Safetensors st(p);

    std::vector<float> fused(3 * k_d, 0.0f);
    quant::read_int8_row_scales(st, "s0", k_d, fused.data());
    quant::read_int8_row_scales(st, "s1", k_d, fused.data() + k_d);
    quant::read_int8_row_scales(st, "r2d", k_d, fused.data() + 2 * k_d);
    for (int i = 0; i < k_d; ++i) {
      require(std::abs(fused[static_cast<std::size_t>(i)] - 0.25f) < 1e-7f, "scalar 0D expansion");
      require(std::abs(fused[static_cast<std::size_t>(k_d + i)] - 0.5f) < 1e-7f, "scalar {1} expansion");
      require(std::abs(fused[static_cast<std::size_t>(2 * k_d + i)] - (1.1f + 0.1f * float(i))) < 1e-6f,
              "rowwise {D,1} read");
    }

    std::vector<float> tmp(k_d, 0.0f);
    quant::read_int8_row_scales(st, "s11", k_d, tmp.data());
    for (float v : tmp) require(std::abs(v - 0.75f) < 1e-7f, "scalar {1,1} expansion");
    quant::read_int8_row_scales(st, "r1d", k_d, tmp.data());
    for (int i = 0; i < k_d; ++i) require(std::abs(tmp[static_cast<std::size_t>(i)] - 0.1f * float(i + 1)) < 1e-6f,
                                          "rowwise {D} read");

    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_zero", k_d, tmp.data()); }).empty(), "0 scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_neg", k_d, tmp.data()); }).empty(), "<0 scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_nan", k_d, tmp.data()); }).empty(), "NaN scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_inf", k_d, tmp.data()); }).empty(), "Inf scale fails");
  }

  {
    constexpr int k_rows = 8;
    auto make_buf = [&](std::string name, Dtype dt, std::vector<std::int64_t> sh, const std::vector<float>& vals) {
      std::vector<std::byte> raw;
      if (dt == Dtype::f32) {
        raw.resize(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
      } else if (dt == Dtype::f16) {
        std::vector<__half> h(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) h[i] = __float2half_rn(vals[i]);
        raw.resize(h.size() * sizeof(__half));
        std::memcpy(raw.data(), h.data(), raw.size());
      } else {
        std::vector<__nv_bfloat16> b(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) b[i] = __float2bfloat16_rn(vals[i]);
        raw.resize(b.size() * sizeof(__nv_bfloat16));
        std::memcpy(raw.data(), b.data(), raw.size());
      }
      return TensorBuf{std::move(name), dt, std::move(sh), std::move(raw)};
    };

    const std::vector<float> row_vals = {0.125f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f};
    const std::vector<float> scalar_val = {0.375f};
    const std::vector<std::pair<std::string, std::vector<std::int64_t>>> k_shapes = {
        {"s0", {}},
        {"s1", {1}},
        {"s11", {1, 1}},
        {"r1", {k_rows}},
        {"r2", {k_rows, 1}},
    };
    const std::array<std::pair<std::string, Dtype>, 3> k_dtypes = {{
        {"f32", Dtype::f32},
        {"f16", Dtype::f16},
        {"bf16", Dtype::bf16},
    }};

    std::vector<TensorBuf> valid_pack;
    for (const auto& [sname, sh] : k_shapes) {
      const bool is_row = !sh.empty() && sh[0] == k_rows;
      for (const auto& [dname, dt] : k_dtypes) {
        valid_pack.push_back(make_buf(sname + "_" + dname + ".weight_scale", dt, sh, is_row ? row_vals : scalar_val));
      }
    }
    const fs::path valid_p = td.dir / "scales_15_matrix.safetensors";
    write_pack(valid_p, valid_pack);
    const Safetensors vst(valid_p);
    for (const auto& [sname, sh] : k_shapes) {
      const bool is_row = !sh.empty() && sh[0] == k_rows;
      for (const auto& [dname, dt] : k_dtypes) {
        const std::string pfx = sname + "_" + dname;
        const TensorView& tv = quant::check_int8_row_scales(vst, pfx, k_rows);
        require(tv.dtype == dt, pfx + ": check_int8_row_scales dtype match");
        std::vector<float> got(k_rows, 0.0f);
        quant::read_int8_row_scales(vst, pfx, k_rows, got.data());
        for (int r = 0; r < k_rows; ++r) {
          const float want = is_row ? row_vals[static_cast<std::size_t>(r)] : scalar_val[0];
          require(std::fabs(got[static_cast<std::size_t>(r)] - want) < 1e-6f, pfx + ": scale value parity");
        }

        std::vector<float> expanded;
        const std::span<const std::byte> sc_bytes = quant::read_int8_row_scale_bytes(vst, pfx, k_rows, expanded);
        require(sc_bytes.size() == std::size_t(k_rows) * sizeof(float), pfx + ": exported scale bytes == rows*4");
        const bool expect_borrow = (dt == Dtype::f32 && is_row && tv.data != nullptr);
        require(expanded.empty() == expect_borrow, pfx + ": zero-copy borrow only for rowwise F32");
        if (expect_borrow) require(sc_bytes.data() == tv.data, pfx + ": rowwise F32 zero-copy pointer");
        std::vector<float> exported_f32(k_rows, 0.0f);
        std::memcpy(exported_f32.data(), sc_bytes.data(), sc_bytes.size());
        require(exported_f32 == got, pfx + ": read_int8_row_scale_bytes matches read_int8_row_scales bit-exact");

        const fs::path exp_p = td.dir / ("kept_export_" + pfx + ".safetensors");
        const std::vector<TensorSpec> exp_specs = {
            {"blk.lin.weight_scale", "F32", {k_rows, 1}, static_cast<std::uint64_t>(sc_bytes.size())},
        };
        const std::vector<std::pair<std::string, std::string>> exp_meta = {{"format", "pt"}};
        SafetensorsStreamWriter writer(exp_p, exp_specs, exp_meta);
        writer.write_host(sc_bytes.data(), sc_bytes.size());
        writer.finish();
        const Safetensors est(exp_p);
        const TensorView& etv = est.at("blk.lin.weight_scale");
        require(etv.dtype == Dtype::f32 && etv.shape == std::vector<std::int64_t>{k_rows, 1} &&
                    etv.bytes == sc_bytes.size() && std::memcmp(etv.data, sc_bytes.data(), sc_bytes.size()) == 0,
                pfx + ": kept-INT8 stream-exported {rows,1} F32 scale byte-exact");
      }
    }

    std::vector<std::int32_t> i32_vals(k_rows, 1);
    std::vector<std::byte> i32_raw(i32_vals.size() * sizeof(std::int32_t));
    std::memcpy(i32_raw.data(), i32_vals.data(), i32_raw.size());
    std::vector<TensorBuf> invalid_pack = {
        make_buf("inv_nan.weight_scale", Dtype::f16, {1}, {std::numeric_limits<float>::quiet_NaN()}),
        make_buf("inv_pinf.weight_scale", Dtype::bf16, {1}, {std::numeric_limits<float>::infinity()}),
        make_buf("inv_ninf.weight_scale", Dtype::f32, {1}, {-std::numeric_limits<float>::infinity()}),
        make_buf("inv_zero.weight_scale", Dtype::bf16, {k_rows, 1}, {1.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}),
        make_buf("inv_neg.weight_scale", Dtype::f16, {k_rows}, {1.f, 1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 1.f}),
        make_buf("inv_f16_underflow.weight_scale", Dtype::f16, {1}, {1e-9f}),
        make_buf("inv_rows_plus1.weight_scale", Dtype::f32, {k_rows + 1}, std::vector<float>(k_rows + 1, 0.5f)),
        make_buf("inv_rows_2.weight_scale", Dtype::f32, {k_rows, 2}, std::vector<float>(k_rows * 2, 0.5f)),
        make_buf("inv_2_rows.weight_scale", Dtype::f32, {2, k_rows}, std::vector<float>(k_rows * 2, 0.5f)),
        TensorBuf{"inv_i32.weight_scale", Dtype::i32, {k_rows}, std::move(i32_raw)},
    };
    const fs::path inv_p = td.dir / "scales_invalid_matrix.safetensors";
    write_pack(inv_p, invalid_pack);
    const Safetensors ist(inv_p);
    std::vector<float> sink(k_rows, 0.0f);
    for (const char* pfx : {"inv_nan", "inv_pinf", "inv_ninf", "inv_zero", "inv_neg", "inv_f16_underflow",
                            "inv_rows_plus1", "inv_rows_2", "inv_2_rows", "inv_i32"}) {
      require(!error_of([&] { quant::read_int8_row_scales(ist, pfx, k_rows, sink.data()); }).empty(),
              std::string("invalid weight_scale must fail closed: ") + pfx);
    }

    const fs::path trunc_p = td.dir / "scales_truncated.safetensors";
    write_pack(trunc_p, {f32_buf("tr.weight_scale", {k_rows, 1}, row_vals)});
    fs::resize_file(trunc_p, fs::file_size(trunc_p) - 4);
    require(!error_of([&] {
              const Safetensors tst(trunc_p);
              quant::read_int8_row_scales(tst, "tr", k_rows, sink.data());
            }).empty(),
            "truncated weight_scale file must fail closed");
  }

  {
    const fs::path p = td.dir / "metadata_fallback.safetensors";
    const std::string qmeta = R"({
      "format_version": "1.0",
      "layers": {
        "blocks.0.attn.qkv_proj": {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256},
        "model.diffusion_model.blocks.1.attn.qkv_proj": {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 64},
        "diffusion_model.blocks.2.attn.qkv_proj": {"format": "nvfp4"},
        "blocks.3.bad_w4a8": {"format": "asym_w4a8_int8", "convrot": true, "convrot_groupsize": 256},
        "blocks.3.no_rot": {"format": "int8_tensorwise", "convrot": false},
        "blocks.3.bad_entry": "not-an-object",
        "override_me": {"format": "int8_tensorwise", "convrot": false}
      }
    })";
    const TensorBuf override_cq =
        u8_buf("override_me.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})");
    const std::vector<std::pair<std::string, TensorView>> views{
        {override_cq.name,
         TensorView{override_cq.dtype, override_cq.shape, override_cq.bytes.data(), override_cq.bytes.size()}},
    };
    const std::vector<std::pair<std::string, std::string>> meta{{"_quantization_metadata", qmeta}};
    write_safetensors(p, views, meta);
    const Safetensors st(p);

    require(quant::has_comfy_quant(st, "blocks.0.attn.qkv_proj"), "metadata exact key");
    require(quant::has_comfy_quant(st, "model.diffusion_model.blocks.0.attn.qkv_proj"),
            "metadata strips model.diffusion_model.");
    require(quant::has_comfy_quant(st, "diffusion_model.blocks.0.attn.qkv_proj"), "metadata strips diffusion_model.");
    require(quant::has_comfy_quant(st, "blocks.1.attn.qkv_proj"),
            "metadata reverse matches model.diffusion_model. key");
    require(quant::has_comfy_quant(st, "blocks.2.attn.qkv_proj"), "metadata reverse matches diffusion_model. key");
    require(!quant::has_comfy_quant(st, "blocks.99.attn.qkv_proj"), "metadata missing key");

    require(quant::read_int8_convrot_groupsize(st, "model.diffusion_model.blocks.0.attn.qkv_proj", 2560) == 256,
            "metadata fallback groupsize=256");
    require(quant::read_int8_convrot_groupsize(st, "diffusion_model.blocks.0.attn.qkv_proj", 2560) == 256,
            "diffusion_model. prefix fallback groupsize=256");
    require(quant::read_int8_convrot_groupsize(st, "blocks.1.attn.qkv_proj", 2688) == 64,
            "reverse prefix lookup groupsize=64");
    quant::verify_convrot_256(st, "model.diffusion_model.blocks.0.attn.qkv_proj", 2560);

    const auto nv_spec = quant::read_comfy_quant_spec(st, "blocks.2.attn.qkv_proj");
    require(nv_spec.has_value() && nv_spec->format == "nvfp4" && !nv_spec->convrot.has_value(),
            "read_comfy_quant_spec exposes nvfp4 format from metadata");

    require(quant::read_int8_convrot_groupsize(st, "override_me", 2560) == 256,
            ".comfy_quant tensor takes precedence over _quantization_metadata");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "blocks.99.attn.qkv_proj", 2560); }).empty(),
            "missing tensor and metadata fails");
    require(error_of([&] { quant::verify_convrot_256(st, "blocks.3.bad_w4a8", 256); }).find("asym_w4a8_int8") !=
                std::string::npos,
            "metadata asym_w4a8_int8 fails closed");
    require(!error_of([&] { quant::verify_convrot_256(st, "blocks.3.no_rot", 256); }).empty(),
            "metadata convrot=false fails verify_convrot_256");
    require(!error_of([&] { (void)quant::has_comfy_quant(st, "blocks.3.bad_entry"); }).empty(),
            "non-object metadata layer entry fails closed");
  }

  for (const std::pair<const char*, const char*>& bad_case : {
           std::pair{"empty_qmeta.safetensors", ""},
           std::pair{"bad_json_qmeta.safetensors", "{not json"},
           std::pair{"no_layers_qmeta.safetensors", R"({"format_version":"1.0"})"},
           std::pair{"bad_layers_qmeta.safetensors", R"({"layers":[1,2,3]})"},
       }) {
    const fs::path p = td.dir / bad_case.first;
    const std::vector<std::pair<std::string, TensorView>> empty_views;
    const std::vector<std::pair<std::string, std::string>> bad_meta{{"_quantization_metadata", bad_case.second}};
    write_safetensors(p, empty_views, bad_meta);
    const Safetensors st(p);
    require(!error_of([&] { (void)quant::has_comfy_quant(st, "blocks.0.attn.qkv_proj"); }).empty(),
            std::string("malformed _quantization_metadata must fail closed in has_comfy_quant: ") + bad_case.first);
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "blocks.0.attn.qkv_proj", 256); }).empty(),
            std::string("malformed _quantization_metadata must fail closed in read_int8_convrot_groupsize: ") +
                bad_case.first);
  }
}

}

int main() {
  return check::run("convrot_quant_ssot", [] { test_convrot_ssot(); });
}
