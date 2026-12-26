#include "common/bf16_support.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_internal.h"
#include "models/h3/dit_weights_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace detail = tela::model::detail;
using Range = std::pair<std::size_t, std::size_t>;

std::vector<std::byte> make_bytes(std::size_t n, std::uint32_t seed) {
  std::vector<std::byte> out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = static_cast<std::byte>((i * 131u + seed * 37u + (i >> 7)) & 0xffu);
  return out;
}

std::span<const std::byte> view_span(const tela::TensorView& tv) {
  return {tv.data, tv.bytes};
}

std::size_t verify_complement(std::size_t lo_bound, std::size_t hi_bound, const std::vector<Range>& excluded,
                              const std::vector<Range>& d2h, const char* label) {
  std::vector<Range> all;
  all.reserve(excluded.size() + d2h.size());
  for (const auto& [off, len] : excluded) {
    require(len > 0 && off >= lo_bound && off + len <= hi_bound, std::string(label) + ": excluded in bounds");
    all.push_back({off, off + len});
  }
  std::size_t d2h_sum = 0;
  std::size_t prev_end = lo_bound;
  for (const auto& [off, len] : d2h) {
    require(len > 0 && off >= lo_bound && off + len <= hi_bound, std::string(label) + ": d2h in bounds");
    require(off >= prev_end, std::string(label) + ": d2h sorted and non-overlapping");
    prev_end = off + len;
    d2h_sum += len;
    all.push_back({off, off + len});
  }
  std::sort(all.begin(), all.end());
  std::size_t cursor = lo_bound;
  for (const auto& [a, b] : all) {
    require(a == cursor, std::string(label) + ": exact non-overlapping total coverage");
    cursor = b;
  }
  require(cursor == hi_bound, std::string(label) + ": coverage reaches hi_bound");
  return d2h_sum;
}

struct PlacedLayer {
  std::vector<std::byte> stage_mem;
  std::uintptr_t stage_base = 0;
  std::size_t layer_intra = 0;
  std::size_t layer_bytes = 0;
  tela::linear::Weight out{};
};

PlacedLayer make_stage(std::size_t prefix_bytes, std::size_t layer_bytes) {
  PlacedLayer p;
  p.layer_intra = tela::round_up(prefix_bytes, std::size_t(256));
  p.layer_bytes = layer_bytes;
  p.stage_mem.resize(p.layer_intra + layer_bytes + 512, std::byte{0xee});
  const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(p.stage_mem.data());
  p.stage_base = tela::round_up(raw, std::uintptr_t(256));
  return p;
}

std::size_t intra_of(const void* ptr, std::uintptr_t stage_base) {
  return reinterpret_cast<std::uintptr_t>(ptr) - stage_base;
}

void test_int8_borrow_complement(const fs::path& dir) {
  for (int rows : {256, 32}) {
    constexpr int cols = 256;
    const std::vector<std::byte> w_buf = make_bytes(std::size_t(rows) * cols, 11);
    const std::vector<std::byte> s_buf = make_bytes(std::size_t(rows) * sizeof(float), 12);
    const fs::path p = dir / ("int8_" + std::to_string(rows) + ".safetensors");
    const std::vector<std::pair<std::string, tela::TensorView>> tensors = {
        {"w", {tela::Dtype::i8, {rows, cols}, w_buf.data(), w_buf.size()}},
        {"s", {tela::Dtype::f32, {rows, 1}, s_buf.data(), s_buf.size()}},
    };
    tela::write_safetensors(p, tensors);
    auto st = std::make_shared<tela::Safetensors>(p);
    const auto w_sp = view_span(st->at("w"));
    const auto s_sp = view_span(st->at("s"));
    const std::size_t lbytes = tela::linear::weight_bytes(tela::linear::Format::int8, rows, cols);

    PlacedLayer pl = make_stage(512, lbytes);
    void* out_mem = reinterpret_cast<void*>(pl.stage_base + pl.layer_intra);
    pl.out = detail::wrap_weight(out_mem, tela::linear::Format::int8, rows, cols);

    const detail::QuantBorrowPlan bp =
        detail::plan_quant_borrow(true, st.get(), tela::linear::Format::int8, w_sp, s_sp, {}, {}, {});
    require(bp.codes && bp.scale && !bp.lora_up && !bp.smooth && !bp.lora_down, "int8 borrows codes and scale");

    tela::Heap heap;
    heap.set_spill_dir(dir / "int8_spill");
    heap.reserve_host(pl.layer_intra + lbytes);
    std::vector<Range> d2h;
    detail::apply_quant_borrows(0, pl.stage_base, pl.layer_intra, lbytes, pl.out, w_sp.size(), bp, false, st, &heap,
                                d2h);
    const std::vector<Range> excl = {{intra_of(pl.out.codes, pl.stage_base), w_sp.size()},
                                     {intra_of(pl.out.scale, pl.stage_base), s_sp.size()}};
    const std::size_t d2h_bytes = verify_complement(pl.layer_intra, pl.layer_intra + lbytes, excl, d2h, "int8");
    require(heap.borrowed_bytes() == w_sp.size() + s_sp.size(), "int8 heap borrowed_bytes exact");
    require(heap.spill_bytes() == 0 && heap.spill_session() == nullptr, "int8 opens zero spill session on borrow");
    if (rows == 256) {
      require(d2h.empty() && d2h_bytes == 0, "aligned int8 produces zero d2h bytes");
    } else {
      require(d2h_bytes == lbytes - w_sp.size() - s_sp.size() && d2h_bytes < lbytes / 16,
              "unaligned int8 spills only alignment padding");
    }

    const detail::QuantBorrowPlan no_bp =
        detail::plan_quant_borrow(false, st.get(), tela::linear::Format::int8, w_sp, s_sp, {}, {}, {});
    require(!no_bp.codes && !no_bp.scale, "int8 borrow disabled");
    std::vector<Range> ram_d2h;
    detail::apply_quant_borrows(0, pl.stage_base, pl.layer_intra, lbytes, pl.out, w_sp.size(), no_bp, true, st, nullptr,
                                ram_d2h);
    const std::vector<Range> ram_excl = {{intra_of(pl.out.codes, pl.stage_base), w_sp.size()}};
    const std::size_t ram_d2h_bytes =
        verify_complement(pl.layer_intra, pl.layer_intra + lbytes, ram_excl, ram_d2h, "int8_ram_host_copy");
    require(ram_d2h_bytes == lbytes - w_sp.size(), "int8 non-borrow excludes host-copied codes from d2h");
  }
}

void test_int4_borrow_complement(const fs::path& dir) {
  constexpr int rows = 256, cols = 256;
  for (int group : {64, 128, 256}) {
    for (int rank : {16, 32}) {
      for (bool with_smooth : {true, false}) {
        const std::vector<std::byte> qw = make_bytes(std::size_t(rows) * (cols / 2), 21);
        const std::vector<std::byte> ws = make_bytes(std::size_t(rows) * (cols / group) * 2, 22);
        const std::vector<std::byte> lu = make_bytes(std::size_t(rows) * rank * 2, 23);
        const std::vector<std::byte> ld = make_bytes(std::size_t(rank) * cols * 2, 24);
        const std::vector<std::byte> sm = make_bytes(std::size_t(cols) * 2, 25);
        std::vector<std::pair<std::string, tela::TensorView>> tensors = {
            {"qw", {tela::Dtype::u8, {rows, cols / 2}, qw.data(), qw.size()}},
            {"ws", {tela::Dtype::f16, {rows, cols / group}, ws.data(), ws.size()}},
            {"lu", {tela::Dtype::bf16, {rows, rank}, lu.data(), lu.size()}},
            {"ld", {tela::Dtype::bf16, {rank, cols}, ld.data(), ld.size()}},
        };
        if (with_smooth) tensors.push_back({"sm", {tela::Dtype::bf16, {cols}, sm.data(), sm.size()}});
        const fs::path p = dir / ("int4_g" + std::to_string(group) + "_r" + std::to_string(rank) + "_" +
                                  (with_smooth ? "sm" : "nosm") + ".safetensors");
        tela::write_safetensors(p, tensors);
        auto st = std::make_shared<tela::Safetensors>(p);

        const auto qw_sp = view_span(st->at("qw"));
        const auto ws_sp = view_span(st->at("ws"));
        const auto lu_sp = view_span(st->at("lu"));
        const auto ld_sp = view_span(st->at("ld"));
        const auto sm_sp = with_smooth ? view_span(st->at("sm")) : std::span<const std::byte>{};
        const std::size_t lbytes = tela::linear::int4::weight_bytes(rows, cols, rank, group);

        PlacedLayer pl = make_stage(768, lbytes);
        void* out_mem = reinterpret_cast<void*>(pl.stage_base + pl.layer_intra);
        pl.out = tela::linear::int4::place_weight(out_mem, rows, cols, rank, group);

        const detail::QuantBorrowPlan bp =
            detail::plan_quant_borrow(true, st.get(), tela::linear::Format::int4, qw_sp, ws_sp, lu_sp, sm_sp, ld_sp);
        require(bp.codes && !bp.scale && bp.lora_up, "int4 borrows codes and lora_up");
        require(bp.smooth == with_smooth, "int4 smooth borrow matches presence");
        require(bp.lora_down == !with_smooth, "int4 borrows lora_down only when smooth is absent");

        tela::Heap heap;
        heap.reserve_host(pl.layer_intra + lbytes);
        std::vector<Range> d2h;
        detail::apply_quant_borrows(0, pl.stage_base, pl.layer_intra, lbytes, pl.out, qw_sp.size(), bp, false, st,
                                    &heap, d2h);
        std::vector<Range> excl = {{intra_of(pl.out.codes, pl.stage_base), qw_sp.size()},
                                   {intra_of(pl.out.lora_up, pl.stage_base), lu_sp.size()}};
        if (with_smooth) excl.push_back({intra_of(pl.out.smooth_scale, pl.stage_base), sm_sp.size()});
        else excl.push_back({intra_of(pl.out.lora_down, pl.stage_base), ld_sp.size()});

        const std::size_t d2h_bytes = verify_complement(pl.layer_intra, pl.layer_intra + lbytes, excl, d2h, "int4");
        require(heap.borrowed_bytes() + d2h_bytes == lbytes, "int4 borrowed + d2h == layer_bytes");
        require(d2h_bytes < lbytes / 2, "int4 complement cuts spill below 50% of full layer");

        const detail::QuantBorrowPlan no_bp =
            detail::plan_quant_borrow(false, st.get(), tela::linear::Format::int4, qw_sp, ws_sp, lu_sp, sm_sp, ld_sp);
        std::vector<Range> ram_d2h;
        detail::apply_quant_borrows(0, pl.stage_base, pl.layer_intra, lbytes, pl.out, qw_sp.size(), no_bp, true, st,
                                    nullptr, ram_d2h);
        const std::size_t ram_d2h_bytes = verify_complement(pl.layer_intra, pl.layer_intra + lbytes,
                                                            {{intra_of(pl.out.codes, pl.stage_base), qw_sp.size()}},
                                                            ram_d2h, "int4_ram_host_copy");
        require(ram_d2h_bytes == lbytes - qw_sp.size(), "int4 non-borrow excludes host-copied codes from d2h");
      }
    }
  }
}

void test_nvfp4_borrow_complement(const fs::path& dir) {
  constexpr int rows = 256, cols = 256, hadamard = 16;
  for (bool has_smooth : {false, true}) {
    for (int rank : {0, 32}) {
      const std::vector<std::byte> w = make_bytes(std::size_t(rows) * (cols / 2), 31);
      const std::vector<std::byte> ws = make_bytes(std::size_t(rows) * (cols / 16), 32);
      const std::vector<std::byte> lu = make_bytes(std::size_t(rows) * std::max(rank, 1) * 2, 33);
      const std::vector<std::byte> ld = make_bytes(std::size_t(std::max(rank, 1)) * cols * 2, 34);
      const std::vector<std::byte> sm = make_bytes(std::size_t(cols) * 2, 35);
      std::vector<std::pair<std::string, tela::TensorView>> tensors = {
          {"w", {tela::Dtype::u8, {rows, cols / 2}, w.data(), w.size()}},
          {"ws", {tela::Dtype::f8_e4m3, {rows, cols / 16}, ws.data(), ws.size()}},
      };
      if (has_smooth) tensors.push_back({"sm", {tela::Dtype::bf16, {cols}, sm.data(), sm.size()}});
      if (rank > 0) {
        tensors.push_back({"lu", {tela::Dtype::bf16, {rows, rank}, lu.data(), lu.size()}});
        tensors.push_back({"ld", {tela::Dtype::bf16, {rank, cols}, ld.data(), ld.size()}});
      }
      const fs::path p = dir / ("nvfp4_sm" + std::to_string(int(has_smooth)) + "_r" + std::to_string(rank) +
                                ".safetensors");
      tela::write_safetensors(p, tensors);
      auto st = std::make_shared<tela::Safetensors>(p);

      const auto w_sp = view_span(st->at("w"));
      const auto ws_sp = view_span(st->at("ws"));
      const auto lu_sp = rank > 0 ? view_span(st->at("lu")) : std::span<const std::byte>{};
      const auto ld_sp = rank > 0 ? view_span(st->at("ld")) : std::span<const std::byte>{};
      const auto sm_sp = has_smooth ? view_span(st->at("sm")) : std::span<const std::byte>{};
      const std::size_t lbytes = tela::linear::nvfp4::weight_bytes(rows, cols, has_smooth, rank);

      PlacedLayer pl = make_stage(1024, lbytes);
      void* out_mem = reinterpret_cast<void*>(pl.stage_base + pl.layer_intra);
      pl.out = tela::linear::nvfp4::place_weight(out_mem, rows, cols, hadamard, has_smooth, rank);

      const detail::QuantBorrowPlan bp =
          detail::plan_quant_borrow(true, st.get(), tela::linear::Format::nvfp4, w_sp, ws_sp, lu_sp, sm_sp, ld_sp);
      require(bp.codes && !bp.scale, "nvfp4 borrows codes and keeps packed scales in d2h");
      require(bp.smooth == has_smooth, "nvfp4 smooth borrow matches presence");
      require(bp.lora_up == (rank > 0), "nvfp4 lora_up borrow matches rank");
      require(bp.lora_down == (rank > 0 && !has_smooth), "nvfp4 borrows lora_down only when rank > 0 and no smooth");

      tela::Heap heap;
      heap.reserve_host(pl.layer_intra + lbytes);
      std::vector<Range> d2h;
      detail::apply_quant_borrows(0, pl.stage_base, pl.layer_intra, lbytes, pl.out, w_sp.size(), bp, false, st, &heap,
                                  d2h);
      std::vector<Range> excl = {{intra_of(pl.out.codes, pl.stage_base), w_sp.size()}};
      if (has_smooth) excl.push_back({intra_of(pl.out.smooth_scale, pl.stage_base), sm_sp.size()});
      if (rank > 0) excl.push_back({intra_of(pl.out.lora_up, pl.stage_base), lu_sp.size()});
      if (rank > 0 && !has_smooth) excl.push_back({intra_of(pl.out.lora_down, pl.stage_base), ld_sp.size()});

      const std::size_t d2h_bytes = verify_complement(pl.layer_intra, pl.layer_intra + lbytes, excl, d2h, "nvfp4");
      require(heap.borrowed_bytes() + d2h_bytes == lbytes, "nvfp4 borrowed + d2h == layer_bytes");
      require(d2h_bytes < lbytes / 2, "nvfp4 complement cuts spill below 50% of full layer");

      const detail::QuantBorrowPlan no_bp =
          detail::plan_quant_borrow(false, st.get(), tela::linear::Format::nvfp4, w_sp, ws_sp, lu_sp, sm_sp, ld_sp);
      std::vector<Range> ram_d2h;
      detail::apply_quant_borrows(0, pl.stage_base, pl.layer_intra, lbytes, pl.out, w_sp.size(), no_bp, true, st,
                                  nullptr, ram_d2h);
      const std::size_t ram_d2h_bytes = verify_complement(pl.layer_intra, pl.layer_intra + lbytes,
                                                          {{intra_of(pl.out.codes, pl.stage_base), w_sp.size()}},
                                                          ram_d2h, "nvfp4_ram_host_copy");
      require(ram_d2h_bytes == lbytes - w_sp.size(), "nvfp4 non-borrow excludes host-copied codes from d2h");
    }
  }
}

void test_multilayer_block_spill_reduction_and_reassembly(const fs::path& dir) {
  constexpr int rows = 512, cols = 256, rank = 32, group = 128;
  constexpr std::size_t k_block_offset = 4096;
  constexpr std::size_t k_hdr_bytes = 2048;

  const std::vector<std::byte> qw = make_bytes(std::size_t(rows) * (cols / 2), 41);
  const std::vector<std::byte> ws = make_bytes(std::size_t(rows) * (cols / group) * 2, 42);
  const std::vector<std::byte> lu = make_bytes(std::size_t(rows) * rank * 2, 43);
  const std::vector<std::byte> ld = make_bytes(std::size_t(rank) * cols * 2, 44);
  const std::vector<std::byte> sm = make_bytes(std::size_t(cols) * 2, 45);
  const fs::path p = dir / "block_int4.safetensors";
  const std::vector<std::pair<std::string, tela::TensorView>> tensors = {
      {"qw", {tela::Dtype::u8, {rows, cols / 2}, qw.data(), qw.size()}},
      {"ws", {tela::Dtype::f16, {rows, cols / group}, ws.data(), ws.size()}},
      {"lu", {tela::Dtype::bf16, {rows, rank}, lu.data(), lu.size()}},
      {"ld", {tela::Dtype::bf16, {rank, cols}, ld.data(), ld.size()}},
      {"sm", {tela::Dtype::bf16, {cols}, sm.data(), sm.size()}},
  };
  tela::write_safetensors(p, tensors);
  auto st = std::make_shared<tela::Safetensors>(p);
  const auto qw_sp = view_span(st->at("qw"));
  const auto ws_sp = view_span(st->at("ws"));
  const auto lu_sp = view_span(st->at("lu"));
  const auto ld_sp = view_span(st->at("ld"));
  const auto sm_sp = view_span(st->at("sm"));

  const std::size_t lbytes = tela::linear::int4::weight_bytes(rows, cols, rank, group);
  std::size_t cursor = k_hdr_bytes;
  std::vector<std::size_t> layer_intras;
  for (int j = 0; j < 4; ++j) {
    cursor = tela::round_up(cursor, std::size_t(256));
    layer_intras.push_back(cursor);
    cursor += lbytes;
  }
  const std::size_t block_bytes = cursor;

  std::vector<std::byte> stage_buf(block_bytes + 512);
  const std::uintptr_t stage_base = tela::round_up(reinterpret_cast<std::uintptr_t>(stage_buf.data()),
                                                   std::uintptr_t(256));
  auto* stage = reinterpret_cast<std::byte*>(stage_base);
  const std::vector<std::byte> expected_block = make_bytes(block_bytes, 99);
  std::memcpy(stage, expected_block.data(), block_bytes);

  tela::Heap heap;
  heap.reserve_host(k_block_offset + block_bytes);
  std::vector<Range> d2h_ranges = {{0, k_hdr_bytes}};
  std::vector<Range> all_borrowed;

  for (int j = 0; j < 4; ++j) {
    const std::size_t intra = layer_intras[static_cast<std::size_t>(j)];
    const tela::linear::Weight out = tela::linear::int4::place_weight(stage + intra, rows, cols, rank, group);
    std::memcpy(out.codes, qw_sp.data(), qw_sp.size());
    std::memcpy(const_cast<__nv_bfloat16*>(out.lora_up), lu_sp.data(), lu_sp.size());
    std::memcpy(const_cast<__nv_bfloat16*>(out.smooth_scale), sm_sp.data(), sm_sp.size());

    const detail::QuantBorrowPlan bp =
        detail::plan_quant_borrow(true, st.get(), tela::linear::Format::int4, qw_sp, ws_sp, lu_sp, sm_sp, ld_sp);
    detail::apply_quant_borrows(k_block_offset, stage_base, intra, lbytes, out, qw_sp.size(), bp, false, st, &heap,
                                d2h_ranges);
    all_borrowed.push_back({intra_of(out.codes, stage_base), qw_sp.size()});
    all_borrowed.push_back({intra_of(out.lora_up, stage_base), lu_sp.size()});
    all_borrowed.push_back({intra_of(out.smooth_scale, stage_base), sm_sp.size()});
  }

  const std::size_t d2h_total = verify_complement(0, block_bytes, all_borrowed, d2h_ranges, "block4_int4");
  require(heap.borrowed_bytes() + d2h_total == block_bytes, "4-linear block borrowed + d2h == block_bytes");

  const fs::path spill_root = dir / "block_spill";
  tela::SpillSession session(spill_root);
  std::vector<std::byte> rebuilt(block_bytes, std::byte{0});
  for (const auto& [off, len] : d2h_ranges) {
    const tela::SpillRange sr = session.write_host(stage + off, len);
    require(sr.file != nullptr && sr.bytes == len, "spilled complement chunk valid");
    std::memcpy(rebuilt.data() + off, sr.file->data() + sr.file_offset, len);
  }
  require(session.written_bytes() == d2h_total, "SpillSession wrote exact complement bytes");
  require(session.written_bytes() * 2 < block_bytes, "strict spill_bytes reduction (< 50% of full block prealloc)");

  for (int j = 0; j < 4; ++j) {
    const std::size_t intra = layer_intras[static_cast<std::size_t>(j)];
    const tela::linear::Weight out = tela::linear::int4::place_weight(stage + intra, rows, cols, rank, group);
    std::memcpy(rebuilt.data() + intra_of(out.codes, stage_base), qw_sp.data(), qw_sp.size());
    std::memcpy(rebuilt.data() + intra_of(out.lora_up, stage_base), lu_sp.data(), lu_sp.size());
    std::memcpy(rebuilt.data() + intra_of(out.smooth_scale, stage_base), sm_sp.data(), sm_sp.size());
  }
  require(std::memcmp(rebuilt.data(), stage, block_bytes) == 0,
          "reassembled block from borrowed checkpoint + spilled complement is bit-exact");
}

}

int main() {
  return check::run("spill_borrow_complement", [] {
    check::ScratchDir tmp("spill_borrow_complement");
    test_int8_borrow_complement(tmp.dir);
    test_int4_borrow_complement(tmp.dir);
    test_nvfp4_borrow_complement(tmp.dir);
    test_multilayer_block_spill_reduction_and_reassembly(tmp.dir);
  });
}
