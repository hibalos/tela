#pragma once

#include "kernels/linear/nvfp4_format.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tela::linear::nvfp4 {

inline void pack_scales_host(const std::uint8_t* linear, std::uint8_t* packed, int rows, int cols) {
  const int blocks = cols / k_block_elems;
  const int k64 = scale_k64_count(cols);
  const int stride = scale_row_stride(rows);
  auto* dst = reinterpret_cast<std::uint32_t*>(packed);
  std::memset(dst, 0, std::size_t(k64) * stride * sizeof(std::uint32_t));
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row_src = linear + std::size_t(r) * blocks;
    for (int k = 0; k < k64; ++k) {
      const int b0 = k * 4;
      const std::uint8_t s0 = (b0 + 0 < blocks) ? row_src[b0 + 0] : 0u;
      const std::uint8_t s1 = (b0 + 1 < blocks) ? row_src[b0 + 1] : 0u;
      const std::uint8_t s2 = (b0 + 2 < blocks) ? row_src[b0 + 2] : 0u;
      const std::uint8_t s3 = (b0 + 3 < blocks) ? row_src[b0 + 3] : 0u;
      dst[std::size_t(k) * stride + r] = pack_sf4(s0, s1, s2, s3);
    }
  }
}

inline void unpack_scales_host(const std::uint8_t* packed, std::uint8_t* linear, int rows, int cols) {
  const int blocks = cols / k_block_elems;
  const int k64 = scale_k64_count(cols);
  const int stride = scale_row_stride(rows);
  const auto* src = reinterpret_cast<const std::uint32_t*>(packed);
  for (int r = 0; r < rows; ++r) {
    std::uint8_t* row_dst = linear + std::size_t(r) * blocks;
    for (int k = 0; k < k64; ++k) {
      const std::uint32_t w = src[std::size_t(k) * stride + r];
      const int b0 = k * 4;
      for (int j = 0; j < 4 && b0 + j < blocks; ++j)
        row_dst[b0 + j] = static_cast<std::uint8_t>((w >> (8 * j)) & 0xFFu);
    }
  }
}

inline float compute_global_scale(const float* data, std::size_t count, bool use_hadamard16 = false) {
  float max_abs = 0.0f;
  if (!use_hadamard16) {
    for (std::size_t i = 0; i < count; ++i) max_abs = std::max(max_abs, std::fabs(data[i]));
  } else {
    for (std::size_t i = 0; i < count; i += k_block_elems) {
      float v[k_block_elems];
      for (int j = 0; j < k_block_elems; ++j) v[j] = data[i + j];
      hadamard16(v);
      for (int j = 0; j < k_block_elems; ++j) max_abs = std::max(max_abs, std::fabs(v[j]));
    }
  }
  return global_scale_from_amax(max_abs);
}

inline void quantize_row_host(const float* row_src, int cols, float s2, std::uint8_t* row_codes,
                              std::uint8_t* row_scales, bool use_hadamard16, bool search_4over6) {
  const int blocks_per_row = cols / k_block_elems;
  for (int b = 0; b < blocks_per_row; ++b) {
    float v[k_block_elems];
    for (int j = 0; j < k_block_elems; ++j) v[j] = row_src[std::size_t(b) * k_block_elems + j];
    if (use_hadamard16) hadamard16(v);
    float blk_max = 0.0f;
    for (int j = 0; j < k_block_elems; ++j) blk_max = std::max(blk_max, std::fabs(v[j]));
    const std::uint8_t sf_code =
        search_4over6 ? choose_sf_4over6(v, blk_max, s2) : encode_ue4m3(blk_max / (k_e2m1_max * s2));
    row_scales[b] = sf_code;
    const float eff = decode_ue4m3(sf_code) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    for (int j = 0; j < k_block_elems; j += 2) {
      row_codes[b * 8 + (j >> 1)] = pack_e2m1_pair(encode_e2m1(v[j] * inv), encode_e2m1(v[j + 1] * inv));
    }
  }
}

inline void quantize_host(const float* src, int rows, int cols, std::uint8_t* codes, std::uint8_t* block_scales,
                          float* global_scale, bool use_hadamard16 = false, bool search_4over6 = false) {
  const float s2 = compute_global_scale(src, std::size_t(rows) * cols, use_hadamard16);
  *global_scale = s2;
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols / 2;
  for (int r = 0; r < rows; ++r) {
    quantize_row_host(src + std::size_t(r) * cols, cols, s2, codes + std::size_t(r) * k_bytes,
                      block_scales + std::size_t(r) * blocks_per_row, use_hadamard16, search_4over6);
  }
}

inline void quantize_rows_host(const float* src, int rows, int cols, std::uint8_t* codes, std::uint8_t* block_scales,
                               float* row_global_scales, bool use_hadamard16 = false, bool search_4over6 = false) {
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols / 2;
  for (int r = 0; r < rows; ++r) {
    const float* row_src = src + std::size_t(r) * cols;
    const float s2 = compute_global_scale(row_src, static_cast<std::size_t>(cols), use_hadamard16);
    row_global_scales[r] = s2;
    quantize_row_host(row_src, cols, s2, codes + std::size_t(r) * k_bytes,
                      block_scales + std::size_t(r) * blocks_per_row, use_hadamard16, search_4over6);
  }
}

inline void dequantize_host(const std::uint8_t* codes, const std::uint8_t* block_scales, float global_scale, int rows,
                            int cols, float* dst, bool use_hadamard16 = false) {
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols / 2;
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row_codes = codes + std::size_t(r) * k_bytes;
    const std::uint8_t* row_scales = block_scales + std::size_t(r) * blocks_per_row;
    float* row_dst = dst + std::size_t(r) * cols;
    for (int b = 0; b < blocks_per_row; ++b) {
      const float eff = decode_ue4m3(row_scales[b]) * global_scale;
      float v[k_block_elems];
      for (int j = 0; j < k_block_elems; j += 2) {
        const std::uint8_t byte = row_codes[b * 8 + (j >> 1)];
        v[j] = decode_e2m1(unpack_e2m1_lo(byte)) * eff;
        v[j + 1] = decode_e2m1(unpack_e2m1_hi(byte)) * eff;
      }
      if (use_hadamard16) hadamard16(v);
      for (int j = 0; j < k_block_elems; ++j) row_dst[b * k_block_elems + j] = v[j];
    }
  }
}

inline void gemm_reference_host(const std::uint8_t* qx, const std::uint8_t* sx, const float* sx2,
                                const std::uint8_t* qw, const std::uint8_t* sw, float sw2, int m, int n, int k,
                                double* y_out) {
  const int blocks = k / k_block_elems;
  const int k_bytes = k / 2;
  for (int mi = 0; mi < m; ++mi) {
    const std::uint8_t* x_row = qx + std::size_t(mi) * k_bytes;
    const std::uint8_t* xs_row = sx + std::size_t(mi) * blocks;
    const double g_scale = double(sx2[mi]) * double(sw2);
    for (int ni = 0; ni < n; ++ni) {
      const std::uint8_t* w_row = qw + std::size_t(ni) * k_bytes;
      const std::uint8_t* ws_row = sw + std::size_t(ni) * blocks;
      double acc = 0.0;
      for (int b = 0; b < blocks; ++b) {
        double dot = 0.0;
        for (int j = 0; j < 8; ++j) {
          const std::uint8_t xb = x_row[b * 8 + j];
          const std::uint8_t wb = w_row[b * 8 + j];
          dot += double(decode_e2m1(unpack_e2m1_lo(xb))) * double(decode_e2m1(unpack_e2m1_lo(wb)));
          dot += double(decode_e2m1(unpack_e2m1_hi(xb))) * double(decode_e2m1(unpack_e2m1_hi(wb)));
        }
        acc += dot * double(decode_ue4m3(xs_row[b])) * double(decode_ue4m3(ws_row[b]));
      }
      y_out[std::size_t(mi) * n + ni] = acc * g_scale;
    }
  }
}

inline void quantize_mxfp8_rows_host(const float* src, int rows, int cols, std::uint8_t* codes,
                                     std::uint8_t* block_scales, bool use_hadamard16 = false) {
  const int blocks32 = cols / k_mxfp8_block;
  for (int r = 0; r < rows; ++r) {
    const float* row_src = src + std::size_t(r) * cols;
    std::uint8_t* row_codes = codes + std::size_t(r) * cols;
    std::uint8_t* row_scales = block_scales + std::size_t(r) * blocks32;
    for (int b = 0; b < blocks32; ++b) {
      float v0[k_block_elems], v1[k_block_elems];
      for (int j = 0; j < k_block_elems; ++j) {
        v0[j] = row_src[std::size_t(b) * k_mxfp8_block + j];
        v1[j] = row_src[std::size_t(b) * k_mxfp8_block + k_block_elems + j];
      }
      if (use_hadamard16) {
        hadamard16(v0);
        hadamard16(v1);
      }
      float blk_max = 0.0f;
      for (int j = 0; j < k_block_elems; ++j) {
        blk_max = std::max(blk_max, std::fabs(v0[j]));
        blk_max = std::max(blk_max, std::fabs(v1[j]));
      }
      std::uint8_t sf = 127u;
      float inv = 0.0f;
      if (blk_max > 0.0f) {
        sf = encode_ue8m0_ceil(std::max(blk_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
        inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
      }
      row_scales[b] = sf;
      for (int j = 0; j < k_block_elems; ++j) {
        row_codes[std::size_t(b) * k_mxfp8_block + j] = encode_e4m3(v0[j] * inv);
        row_codes[std::size_t(b) * k_mxfp8_block + k_block_elems + j] = encode_e4m3(v1[j] * inv);
      }
    }
  }
}

inline void gemm_a8_reference_host(const std::uint8_t* qx, const std::uint8_t* sx, const std::uint8_t* qw,
                                   const std::uint8_t* sw, float sw2, int m, int n, int k, double* y_out) {
  const int blocks32 = k / k_mxfp8_block;
  const int blocks16 = k / k_block_elems;
  const int k_bytes = k / 2;
  for (int mi = 0; mi < m; ++mi) {
    const std::uint8_t* x_row = qx + std::size_t(mi) * k;
    const std::uint8_t* xs_row = sx + std::size_t(mi) * blocks32;
    for (int ni = 0; ni < n; ++ni) {
      const std::uint8_t* w_row = qw + std::size_t(ni) * k_bytes;
      const std::uint8_t* ws_row = sw + std::size_t(ni) * blocks16;
      double acc = 0.0;
      for (int b32 = 0; b32 < blocks32; ++b32) {
        const double sx_f = double(decode_ue8m0(xs_row[b32]));
        const float f0 = decode_ue4m3(ws_row[b32 * 2]);
        const float f1 = decode_ue4m3(ws_row[b32 * 2 + 1]);
        const float fmax = std::max(f0, f1);
        if (!(fmax > 0.0f)) continue;
        const std::uint8_t e_sh =
            encode_ue8m0_ceil(std::max(fmax * (k_e2m1_max / k_ue4m3_max), bits_to_float(0x00400000u)));
        const float inv_sh = decode_ue8m0(static_cast<std::uint8_t>(254u - e_sh));
        const double sw_sh = double(decode_ue8m0(e_sh));
        const float m_arr[2] = {f0 * inv_sh, f1 * inv_sh};
        double dot = 0.0;
        for (int h = 0; h < 2; ++h) {
          const int b16 = b32 * 2 + h;
          const float mh = m_arr[h];
          for (int j = 0; j < 8; ++j) {
            const std::uint8_t wb = w_row[b16 * 8 + j];
            const int col = b16 * 16 + 2 * j;
            const float w0 = decode_e4m3(encode_e4m3(decode_e2m1(unpack_e2m1_lo(wb)) * mh));
            const float w1 = decode_e4m3(encode_e4m3(decode_e2m1(unpack_e2m1_hi(wb)) * mh));
            dot += double(decode_e4m3(x_row[col])) * double(w0);
            dot += double(decode_e4m3(x_row[col + 1])) * double(w1);
          }
        }
        acc += dot * sx_f * sw_sh;
      }
      y_out[std::size_t(mi) * n + ni] = acc * double(sw2);
    }
  }
}

inline void add_low_rank_host(const float* x, const float* lora_down, const float* lora_up, int m, int n, int k,
                              int rank, double* y_out) {
  for (int mi = 0; mi < m; ++mi) {
    double t[k_max_rank] = {};
    for (int r = 0; r < rank; ++r) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) acc += double(x[std::size_t(mi) * k + c]) * double(lora_down[std::size_t(r) * k + c]);
      t[r] = acc;
    }
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int r = 0; r < rank; ++r) acc += t[r] * double(lora_up[std::size_t(ni) * rank + r]);
      y_out[std::size_t(mi) * n + ni] += acc;
    }
  }
}

}
