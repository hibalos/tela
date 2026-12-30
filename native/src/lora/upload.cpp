#include "lora/lora.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <utility>
#include <vector>

namespace tela::lora {
namespace {

constexpr std::size_t k_align = 256;

template <class T>
const T* shift_ptr(const T* p, std::intptr_t d) noexcept {
  return p ? reinterpret_cast<const T*>(reinterpret_cast<std::uintptr_t>(p) + d) : nullptr;
}

std::vector<Factors> materialize_factors(const std::vector<detail::RawFactorSlot>& slots) {
  std::vector<Factors> out;
  out.reserve(slots.size());
  for (const detail::RawFactorSlot& s : slots) {
    switch (s.kind) {
      case AdapterKind::lora:
        out.push_back(Factors::make_lora(static_cast<const __nv_bfloat16*>(s.p0),
                                         static_cast<const __nv_bfloat16*>(s.p1), s.rank, s.out_rows, s.scale,
                                         s.alpha_scale, s.strength, s.row_offset, s.dora, s.dora_input_axis, s.sigma));
        break;
      case AdapterKind::kron:
        out.push_back(Factors::make_kron(static_cast<const __nv_bfloat16*>(s.p0),
                                         static_cast<const __nv_bfloat16*>(s.p1), s.r1, s.c1, s.r2, s.c2, s.swap_halves,
                                         s.scale, s.alpha_scale, s.strength, s.row_offset, s.dora, s.dora_input_axis,
                                         s.sigma));
        break;
      case AdapterKind::loha:
        out.push_back(Factors::make_loha(static_cast<const __nv_bfloat16*>(s.p0),
                                         static_cast<const __nv_bfloat16*>(s.p1),
                                         static_cast<const __nv_bfloat16*>(s.p2),
                                         static_cast<const __nv_bfloat16*>(s.p3), s.loha_r1, s.loha_r2, s.out_rows,
                                         s.scale, s.alpha_scale, s.strength, s.row_offset, s.dora, s.dora_input_axis,
                                         s.sigma));
        break;
      case AdapterKind::diff:
        out.push_back(Factors::make_diff(static_cast<const __nv_bfloat16*>(s.p0), s.out_rows, s.scale, s.strength,
                                         s.row_offset, s.dora, s.dora_input_axis, s.sigma));
        break;
    }
  }
  return out;
}

}  // namespace

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream, PinnedUploader* uploader) {
  struct DevEmitCtx {
    std::byte* at = nullptr;
    cudaStream_t stream = nullptr;
    PinnedUploader* uploader = nullptr;
    std::vector<DevCopy> batch;
    std::deque<std::vector<std::uint16_t>> conv_bf16;
    std::deque<std::vector<float>> conv_f32;

    const void* push_ptr(const void* src, std::size_t bytes) {
      void* dst = at;
      at += round_up(bytes, k_align);
      if (bytes > 0) {
        if (uploader) batch.push_back({dst, ByteSource{static_cast<const std::byte*>(src), bytes, nullptr, 0}});
        else CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
      }
      return dst;
    }
  } ctx{static_cast<std::byte*>(memory), stream, uploader, {}, {}, {}};

  const detail::EmitOps ops{
      &ctx,
      [](void* raw, std::vector<std::uint16_t>&& vec) -> const void* {
        auto* c = static_cast<DevEmitCtx*>(raw);
        c->conv_bf16.push_back(std::move(vec));
        return c->push_ptr(c->conv_bf16.back().data(), c->conv_bf16.back().size() * sizeof(std::uint16_t));
      },
      [](void* raw, const Safetensors& map, const TensorView& view, std::size_t bytes) -> const void* {
        auto* c = static_cast<DevEmitCtx*>(raw);
        void* dst = c->at;
        c->at += round_up(bytes, k_align);
        if (c->uploader) c->batch.push_back({dst, map.slice(view)});
        else if (bytes > 0) CUDA_CHECK(cudaMemcpyAsync(dst, view.data, bytes, cudaMemcpyHostToDevice, c->stream));
        return dst;
      },
      [](void* raw, std::vector<float>&& vec) -> const float* {
        auto* c = static_cast<DevEmitCtx*>(raw);
        c->conv_f32.push_back(std::move(vec));
        return static_cast<const float*>(
            c->push_ptr(c->conv_f32.back().data(), c->conv_f32.back().size() * sizeof(float)));
      },
  };

  const std::vector<detail::RawFactorSlot> slots = detail::emit_factor_slots(stack, apply, key, ops);
  if (slots.empty()) return {};
  if (uploader && !ctx.batch.empty()) uploader->upload_batch(ctx.batch, stream);
  else if (!ctx.conv_bf16.empty() || !ctx.conv_f32.empty()) gpu::sync_setup(stream);
  return materialize_factors(slots);
}

std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key, std::byte* host_dst,
                                       std::uintptr_t va_base, PinnedUploader* uploader) {
  struct HostEmitCtx {
    std::byte* host_dst = nullptr;
    std::uintptr_t va_base = 0;
    PinnedUploader* uploader = nullptr;
    std::vector<HostCopy> host_batch;
    std::size_t off = 0;

    std::uintptr_t step(std::size_t bytes) noexcept {
      const std::uintptr_t va = va_base + off;
      off += round_up(bytes, k_align);
      return va;
    }
  } ctx{host_dst, va_base, uploader, {}, 0};

  const detail::EmitOps ops{
      &ctx,
      [](void* raw, std::vector<std::uint16_t>&& vec) -> const void* {
        auto* c = static_cast<HostEmitCtx*>(raw);
        const std::size_t bytes = vec.size() * sizeof(std::uint16_t);
        if (bytes > 0) std::memcpy(c->host_dst + c->off, vec.data(), bytes);
        return reinterpret_cast<const void*>(c->step(bytes));
      },
      [](void* raw, const Safetensors& map, const TensorView& view, std::size_t bytes) -> const void* {
        auto* c = static_cast<HostEmitCtx*>(raw);
        if (c->uploader) c->host_batch.push_back({c->host_dst + c->off, map.slice(view)});
        else if (bytes > 0) std::memcpy(c->host_dst + c->off, view.data, bytes);
        return reinterpret_cast<const void*>(c->step(bytes));
      },
      [](void* raw, std::vector<float>&& vec) -> const float* {
        auto* c = static_cast<HostEmitCtx*>(raw);
        const std::size_t bytes = vec.size() * sizeof(float);
        if (bytes > 0) std::memcpy(c->host_dst + c->off, vec.data(), bytes);
        return reinterpret_cast<const float*>(c->step(bytes));
      },
  };

  const std::vector<detail::RawFactorSlot> slots = detail::emit_factor_slots(stack, apply, key, ops);
  if (slots.empty()) return {};
  if (uploader && !ctx.host_batch.empty()) uploader->read_host_batch(ctx.host_batch);
  return materialize_factors(slots);
}

HostFactors read_host(const Stack& stack, Apply apply, std::string_view key) {
  HostFactors hf;
  const std::size_t bytes = factor_bytes(stack, apply, key);
  if (bytes == 0) return hf;
  hf.storage.resize(bytes);
  hf.items = read_factors_host(stack, apply, key, hf.storage.data(), reinterpret_cast<std::uintptr_t>(hf.storage.data()),
                               nullptr);
  return hf;
}

Factors rebase(Factors f, std::uintptr_t old_base, std::uintptr_t new_base) noexcept {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  f.dora_scale = shift_ptr(f.dora_scale, d);
  switch (f.kind) {
    case AdapterKind::lora:
      f.lora.a = shift_ptr(f.lora.a, d);
      f.lora.b = shift_ptr(f.lora.b, d);
      break;
    case AdapterKind::kron:
      f.kron.w1 = shift_ptr(f.kron.w1, d);
      f.kron.w2 = shift_ptr(f.kron.w2, d);
      break;
    case AdapterKind::loha:
      f.loha.w1_a = shift_ptr(f.loha.w1_a, d);
      f.loha.w1_b = shift_ptr(f.loha.w1_b, d);
      f.loha.w2_a = shift_ptr(f.loha.w2_a, d);
      f.loha.w2_b = shift_ptr(f.loha.w2_b, d);
      break;
    case AdapterKind::diff:
      f.diff.delta = shift_ptr(f.diff.delta, d);
      break;
  }
  return f;
}

std::uint64_t hash(const Factors& f) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  auto mix_ptr = [&](const void* p) { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };
  mix(static_cast<std::uint64_t>(f.kind));
  mix((std::uint64_t(std::uint32_t(f.out_rows)) << 32) | std::uint64_t(std::uint32_t(f.row_offset)));
  mix((std::uint64_t(std::bit_cast<std::uint32_t>(f.scale)) << 32) |
      std::uint64_t(std::bit_cast<std::uint32_t>(f.alpha_scale)));
  mix((std::uint64_t(std::bit_cast<std::uint32_t>(f.strength)) << 1) | std::uint64_t(f.dora_input_axis));
  mix((std::uint64_t(std::bit_cast<std::uint32_t>(f.sigma.lo)) << 32) |
      std::uint64_t(std::bit_cast<std::uint32_t>(f.sigma.hi)));
  mix_ptr(f.dora_scale);
  switch (f.kind) {
    case AdapterKind::lora:
      mix_ptr(f.lora.a);
      mix_ptr(f.lora.b);
      mix(std::uint64_t(f.lora.rank));
      break;
    case AdapterKind::kron:
      mix_ptr(f.kron.w1);
      mix_ptr(f.kron.w2);
      mix((std::uint64_t(f.kron.r1) << 32) | std::uint64_t(f.kron.c1));
      mix((std::uint64_t(f.kron.r2) << 32) | std::uint64_t(f.kron.c2));
      mix(std::uint64_t(f.kron.swap_halves));
      break;
    case AdapterKind::loha:
      mix_ptr(f.loha.w1_a);
      mix_ptr(f.loha.w1_b);
      mix_ptr(f.loha.w2_a);
      mix_ptr(f.loha.w2_b);
      mix((std::uint64_t(f.loha.r1) << 32) | std::uint64_t(f.loha.r2));
      break;
    case AdapterKind::diff:
      mix_ptr(f.diff.delta);
      break;
  }
  return h;
}

bool has_sigma_gate(std::span<const Factors> factors) noexcept {
  for (const Factors& f : factors) {
    if (f.sigma.active() && (f.scale != 0.f || (f.dora_scale != nullptr && f.strength != 0.f))) return true;
  }
  return false;
}

std::uint64_t sigma_regime_hash(std::span<const Factors> factors, float sigma) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  for (std::size_t i = 0; i < factors.size(); ++i) {
    const Factors& f = factors[i];
    if (!f.sigma.active()) continue;
    if (f.scale == 0.f && (f.dora_scale == nullptr || f.strength == 0.f)) continue;
    const std::uint64_t active = f.sigma.contains(sigma) ? 1ull : 0ull;
    h = (h ^ ((std::uint64_t(i) << 1) | active)) * 1099511628211ull;
  }
  return h;
}

bool try_slice_factors(std::span<const Factors> src, int row_begin, int count, std::vector<Factors>& dst) {
  dst.clear();
  if (count <= 0) return true;
  for (const Factors& f : src) {
    if (f.strength == 0.f || (f.dora_scale == nullptr && f.scale == 0.f)) continue;
    if (f.dora_scale != nullptr || (f.kind != AdapterKind::lora && f.kind != AdapterKind::kron)) {
      dst.clear();
      return false;
    }
    const int lo = std::max(row_begin, f.row_offset), hi = std::min(row_begin + count, f.row_offset + f.out_rows);
    if (lo >= hi) continue;
    const int rel_lo = lo - f.row_offset, rel_len = hi - lo;
    Factors sf = f;
    sf.out_rows = rel_len;
    sf.row_offset = lo - row_begin;
    if (f.kind == AdapterKind::kron) {
      if (f.kron.swap_halves || f.kron.r2 <= 0 || (rel_lo % f.kron.r2) != 0 || (rel_len % f.kron.r2) != 0) {
        dst.clear();
        return false;
      }
      sf.kron.w1 = f.kron.w1 + std::size_t(rel_lo / f.kron.r2) * std::size_t(f.kron.c1);
      sf.kron.r1 = rel_len / f.kron.r2;
    } else {
      if (f.lora.rank <= 0 || !f.lora.a || !f.lora.b) continue;
      sf.lora.b = f.lora.b + std::size_t(rel_lo) * std::size_t(f.lora.rank);
    }
    dst.push_back(sf);
  }
  return true;
}

}  // namespace tela::lora
