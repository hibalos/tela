#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::model::looped {

using Bf = __nv_bfloat16;

struct Ram {
  const Bf *down = nullptr, *bias = nullptr, *up = nullptr;
  int rank = 0;
};

struct History {
  Bf *entry = nullptr, *previous = nullptr, *anchor = nullptr, *delta = nullptr;
};

void reenter(History state, Bf* h, int rows, int width, float mix, bool first, cudaStream_t stream);
void modulate(Bf* h, const Bf* delta, int rows, int width, Ram ram, int pass, float eta,
              Bf* scratch, int chunk, cudaStream_t stream);
void write_back(Bf* h, const History& state, int rows, int width, const float* alpha, float audio_alpha,
                const std::uint8_t* kinds, cudaStream_t stream);
void xsa(Bf* out, const Bf* v, int rows, int group_heads, int out_stride, int value_stride,
         const std::uint8_t* kinds, float gate, cudaStream_t stream);
void integrate_audio(float* x, const float* rows, int frames, float dt, float* previous, float ratio,
                     cudaStream_t stream);

enum class Storage : std::uint8_t { bf16, int8, fp8 };

struct KvShape {
  int keep = 0, video = 0, group_heads = 0;
  Storage storage = Storage::bf16;
  std::size_t bytes() const;
  std::size_t elements() const;
};

void collect_kv(Bf* dst, const Bf* k, const Bf* v, const Bf* norm, const Bf* rope, const int* index,
                int start, int rows, int stride, KvShape shape, cudaStream_t stream);
void prepare_audio(Bf* qkv, int rows, int group_heads, const Bf* q_norm, const Bf* k_norm, const Bf* rope,
                   cudaStream_t stream);
void store_kv(std::byte* dst, const Bf* src, KvShape shape, cudaStream_t stream);
void restore_kv(Bf* dst, const std::byte* src, KvShape shape, cudaStream_t stream);

}
