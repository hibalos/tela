#include "models/common/hessian.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/common/rng.cuh"
#include "kernels/linear/blas.h"

#include <library_types.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace tela::model::hessian {
namespace {

constexpr std::size_t k_blas_ws_bytes = 16ull << 20;
constexpr std::size_t k_stage_bytes = 16ull << 20;
constexpr std::size_t k_parallel_min_elems = 262144;
constexpr int k_threads = 256;

template <class Fn>
void parallel_for_slices(std::size_t n, Fn&& fn) {
  if (n == 0) return;
  const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
  const std::size_t nt = (n < k_parallel_min_elems) ? 1 : std::min<std::size_t>(8, hw);
  if (nt <= 1) {
    fn(std::size_t(0), n);
    return;
  }
  const std::size_t chunk = (n + nt - 1) / nt;
  std::vector<std::thread> workers;
  workers.reserve(nt - 1);
  for (std::size_t t = 1; t < nt; ++t) {
    const std::size_t begin = t * chunk;
    if (begin >= n) break;
    const std::size_t end = std::min(begin + chunk, n);
    workers.emplace_back([&, begin, end] { fn(begin, end); });
  }
  fn(std::size_t(0), std::min(chunk, n));
  for (std::thread& w : workers) w.join();
}

__global__ void accum_sum_sq_f64_kernel(const __nv_bfloat16* __restrict__ x, double* __restrict__ sum_sq, int rows,
                                        int cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  double acc = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double v = static_cast<double>(__bfloat162float(x[std::size_t(r) * cols + col]));
    acc += v * v;
  }
  sum_sq[col] += acc;
}

__global__ void pack_upper_tri_chunk_kernel(const float* __restrict__ gram, float* __restrict__ dst, int dim,
                                            int row_begin, int row_end, std::size_t base_offset) {
  const int r = row_begin + blockIdx.x;
  if (r >= row_end) return;
  const std::size_t row_off = (std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2) - base_offset;
  const int len = dim - r;
  for (int c = threadIdx.x; c < len; c += blockDim.x) {
    const int col = r + c;
    const float v = (r == col) ? gram[std::size_t(r) * dim + col]
                               : 0.5f * (gram[std::size_t(r) * dim + col] + gram[std::size_t(col) * dim + r]);
    dst[row_off + c] = v;
  }
}

__global__ void gather_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src, const int* __restrict__ row_idx,
                                        __nv_bfloat16* __restrict__ dst, int count, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(count) * cols;
  if (idx >= total) return;
  const int i = static_cast<int>(idx / std::size_t(cols));
  const int c = static_cast<int>(idx % std::size_t(cols));
  dst[idx] = src[std::size_t(row_idx[i]) * cols + c];
}

template <class T>
__global__ void unpack_upper_tri_kernel(const float* __restrict__ tri, T* __restrict__ full, int dim) {
  const int r = blockIdx.x;
  if (r >= dim) return;
  const std::size_t row_off = std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2;
  const int len = dim - r;
  for (int off = threadIdx.x; off < len; off += blockDim.x) {
    const int c = r + off;
    const T v = static_cast<T>(tri[row_off + off]);
    full[std::size_t(r) * dim + c] = v;
    full[std::size_t(c) * dim + r] = v;
  }
}

template <class T>
double trace_of(std::span<const T> mat, int dim, bool packed_upper) {
  double tr = 0.0;
  if (packed_upper) {
    std::size_t off = 0;
    for (int r = 0; r < dim; ++r) {
      tr += static_cast<double>(mat[off]);
      off += static_cast<std::size_t>(dim - r);
    }
  } else {
    for (int r = 0; r < dim; ++r) tr += static_cast<double>(mat[std::size_t(r) * dim + r]);
  }
  return tr;
}

template <class T>
void blend_impl(std::span<const T> h_v, std::span<const T> h_a, int dim, double lambda, std::vector<T>& out,
                bool packed_upper) {
  const std::size_t expected = packed_upper ? upper_tri_elems(dim) : (std::size_t(dim) * dim);
  if (dim <= 0 || h_v.size() != expected || h_a.size() != expected)
    throw std::invalid_argument("hessian::blend_audio_video_hessian: dimension mismatch");
  const double sv = 1.0 / std::max(trace_of(h_v, dim, packed_upper), 1e-12);
  const double sa = lambda / std::max(trace_of(h_a, dim, packed_upper), 1e-12);
  out.resize(expected);
  for (std::size_t i = 0; i < expected; ++i)
    out[i] = static_cast<T>(static_cast<double>(h_v[i]) * sv + static_cast<double>(h_a[i]) * sa);
}

struct TriChunk {
  int row_end = 0;
  std::size_t base_elem = 0;
  std::size_t elems = 0;
};

TriChunk next_upper_tri_chunk(int r, int dim, std::size_t max_elems) {
  TriChunk out;
  out.base_elem = std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2;
  out.row_end = r;
  while (out.row_end < dim && out.elems + std::size_t(dim - out.row_end) <= max_elems) {
    out.elems += std::size_t(dim - out.row_end);
    ++out.row_end;
  }
  return out;
}

void launch_gram_gemm(const __nv_bfloat16* x_dev, float* gram_dev, int dim, int rows, float beta, void* ws,
                      std::size_t ws_bytes, cudaStream_t stream) {
  linear::dense_gemm(linear::DenseGemm{.w = x_dev,
                                       .x = x_dev,
                                       .y = gram_dev,
                                       .m = dim,
                                       .n = dim,
                                       .k = rows,
                                       .ab_type = CUDA_R_16BF,
                                       .cd_type = CUDA_R_32F,
                                       .compute = CUBLAS_COMPUTE_32F,
                                       .ldx = dim,
                                       .ldy = dim,
                                       .alpha = 1.0f,
                                       .beta = beta,
                                       .workspace = ws,
                                       .workspace_bytes = ws_bytes,
                                       .ldw = dim,
                                       .trans_w = false,
                                       .trans_x = true},
                     stream);
}

}

std::size_t upper_tri_elems(int dim) { return (std::size_t(dim) * (std::size_t(dim) + 1)) / 2; }

std::vector<LoadedEntry> read_manifest(const std::filesystem::path& dir) {
  std::ifstream f(dir / "manifest.json");
  if (!f) throw std::runtime_error("hessian::read_manifest: cannot open " + (dir / "manifest.json").string());
  nlohmann::json j;
  f >> j;
  std::vector<LoadedEntry> out;
  const auto& layers = j.at("layers");
  out.reserve(layers.size());
  for (const auto& item : layers) {
    out.push_back(LoadedEntry{
        .name = item.at("name").get<std::string>(),
        .file = item.at("file").get<std::string>(),
        .offset_bytes = item.at("offset").get<std::uint64_t>(),
        .dim = item.at("dim").get<int>(),
        .tokens = item.value("tokens", std::uint64_t(0)),
        .diag_rms_rel_err = item.value("diag_rms_rel_err", 0.0),
    });
  }
  return out;
}

std::vector<float> load_upper_tri(const std::filesystem::path& dir, const LoadedEntry& entry) {
  const std::size_t elems = upper_tri_elems(entry.dim);
  std::vector<float> tri(elems);
  const std::filesystem::path fpath = dir / entry.file;
  std::ifstream f(fpath, std::ios::binary);
  if (!f) throw std::runtime_error("hessian::load_upper_tri: cannot open " + fpath.string());
  f.seekg(static_cast<std::streamoff>(entry.offset_bytes), std::ios::beg);
  if (!f.read(reinterpret_cast<char*>(tri.data()), static_cast<std::streamsize>(elems * sizeof(float))))
    throw std::runtime_error("hessian::load_upper_tri: short read on " + fpath.string());
  return tri;
}

void unpack_upper_tri_f64_dev(const float* tri_dev, double* full_dev, int dim, cudaStream_t stream) {
  if (!tri_dev || !full_dev || dim <= 0) throw std::invalid_argument("unpack_upper_tri_f64_dev: invalid args");
  unpack_upper_tri_kernel<double><<<dim, k_threads, 0, stream>>>(tri_dev, full_dev, dim);
  CUDA_CHECK(cudaGetLastError());
}

void blend_audio_video_hessian(std::span<const float> h_v, std::span<const float> h_a, int dim, float lambda,
                               std::vector<float>& out, bool packed_upper) {
  blend_impl<float>(h_v, h_a, dim, static_cast<double>(lambda), out, packed_upper);
}

void blend_audio_video_hessian_f64(std::span<const double> h_v, std::span<const double> h_a, int dim, double lambda,
                                   std::vector<double>& out, bool packed_upper) {
  blend_impl<double>(h_v, h_a, dim, lambda, out, packed_upper);
}

std::vector<__nv_bfloat16> build_av_act_scales(std::span<const double> diag_v, std::span<const double> diag_a,
                                               float lambda, float ratio_cap, AvScaleMode mode) {
  if (diag_v.empty() || diag_v.size() != diag_a.size())
    throw std::invalid_argument("hessian::build_av_act_scales: size mismatch");
  const double lam = std::clamp(static_cast<double>(lambda), 0.0, 1.0);
  std::vector<__nv_bfloat16> out(diag_v.size());
  for (std::size_t i = 0; i < diag_v.size(); ++i) {
    const double rv = std::sqrt(std::max(diag_v[i], 1e-12));
    double ra = std::sqrt(std::max(diag_a[i], 1e-12));
    if (ratio_cap > 0.0f) ra = std::min(ra, static_cast<double>(ratio_cap) * std::max(rv, 1e-5));
    const double val = (mode == AvScaleMode::capped_max)
                           ? ((lam > 0.0) ? std::max(rv, ra) : rv)
                           : std::sqrt((1.0 - lam) * rv * rv + lam * ra * ra);
    out[i] = __float2bfloat16_rn(static_cast<float>(val));
  }
  return out;
}

Capture::Capture(const CaptureConfig& cfg) : cfg_(cfg) { init(); }

int Capture::group_reservoir_cap(int group_idx) const noexcept {
  const int ng = group_count();
  if (cfg_.reservoir_tokens <= 0 || ng <= 0) return 0;
  return cfg_.reservoir_tokens / ng + (group_idx < (cfg_.reservoir_tokens % ng) ? 1 : 0);
}

void Capture::init() {
  if (cfg_.layers.empty()) throw std::invalid_argument("hessian::Capture: empty layer list");
  if (cfg_.out_dir.empty()) throw std::invalid_argument("hessian::Capture: empty out_dir");
  if (cfg_.group_names.empty()) throw std::invalid_argument("hessian::Capture: empty group_names");

  if (cfg_.max_dim < 0) throw std::invalid_argument("hessian::Capture: negative max_dim");
  int max_block = 0;
  max_dim_ = cfg_.max_dim;
  for (const auto& l : cfg_.layers) {
    if (l.dim <= 0 || (cfg_.max_dim > 0 && l.dim > cfg_.max_dim))
      throw std::invalid_argument("hessian::Capture: dim out of bounds");
    if (l.block < 0) throw std::invalid_argument("hessian::Capture: negative block index");
    max_dim_ = std::max(max_dim_, l.dim);
    max_block = std::max(max_block, l.block);
  }
  small_dim_ = 0;
  for (const auto& l : cfg_.layers) {
    if (l.dim < max_dim_) small_dim_ = std::max(small_dim_, l.dim);
  }
  slot_count_ = (small_dim_ > 0) ? 2 : 1;

  const int ng = group_count();
  states_.resize(cfg_.layers.size());
  block_total_bytes_.assign(std::size_t(max_block + 1), 0);
  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    const auto& l = cfg_.layers[i];
    auto& st = states_[i];
    st.block_offset_bytes = block_total_bytes_[l.block];
    block_total_bytes_[l.block] += upper_tri_elems(l.dim) * sizeof(float);
    st.groups.resize(std::size_t(ng));
    for (int g = 0; g < ng; ++g) {
      st.groups[g].sum_sq.assign(std::size_t(l.dim), 0.0);
      const int g_cap = group_reservoir_cap(g);
      if (g_cap > 0) st.groups[g].reservoir.resize(std::size_t(g_cap) * l.dim);
    }
  }

  blas_ws_bytes_ = k_blas_ws_bytes;
  stage_floats_ = k_stage_bytes / sizeof(float);
  max_res_rows_ = std::max(cfg_.reservoir_tokens, 1);

  auto layout_arena = [&](Bump& b) {
    if (slot_count_ == 2) {
      slots_[0].d_gram = b.alloc<float>(std::size_t(small_dim_) * small_dim_);
      slots_[1].d_gram = b.alloc<float>(std::size_t(max_dim_) * max_dim_);
    } else {
      slots_[0].d_gram = b.alloc<float>(std::size_t(max_dim_) * max_dim_);
      slots_[1].d_gram = nullptr;
    }
    d_stage_ = b.alloc<float>(stage_floats_);
    d_sum_sq_ = b.alloc<double>(std::size_t(max_dim_));
    d_blas_ws_ = b.alloc<std::byte>(blas_ws_bytes_);
    d_row_idx_ = b.alloc<int>(std::size_t(max_res_rows_));
  };
  Bump measure = Bump::measure();
  layout_arena(measure);
  arena_.resize(measure.bytes());
  Bump bump = Bump::over(arena_.at(0), arena_.capacity());
  layout_arena(bump);

  h_stage_.resize(stage_floats_);
  h_disk_buf_.resize(stage_floats_);
  h_sum_sq_.resize(std::size_t(max_dim_));
  prior_clips_.assign(std::size_t(ng), 0);

  for (int g = 0; g < ng; ++g) {
    const std::filesystem::path gdir = cfg_.out_dir / cfg_.group_names[g];
    std::filesystem::create_directories(gdir);
    const std::filesystem::path mpath = gdir / "manifest.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(mpath, ec) || ec) continue;
    std::ifstream mf(mpath);
    if (!mf) continue;
    const nlohmann::json j = nlohmann::json::parse(mf);
    prior_clips_[g] = j.value("clips", 0);
    if (!j.contains("layers")) continue;
    for (const auto& item : j.at("layers")) {
      const std::string name = item.value("name", std::string{});
      const int dim = item.value("dim", 0);
      const std::uint64_t off = item.value("offset", std::uint64_t(0));
      const std::uint64_t toks = item.value("tokens", std::uint64_t(0));
      for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
        if (cfg_.layers[i].name == name && cfg_.layers[i].dim == dim && states_[i].block_offset_bytes == off &&
            toks > 0 && std::filesystem::exists(block_bin_path(g, cfg_.layers[i].block), ec)) {
          states_[i].groups[g].prior_tokens = toks;
          states_[i].groups[g].tokens = toks;
          break;
        }
      }
    }
    const std::filesystem::path spath = gdir / "act_samples.safetensors";
    const int g_cap = group_reservoir_cap(g);
    if (g_cap > 0 && std::filesystem::is_regular_file(spath, ec) && !ec) {
      const Safetensors prior_samples(spath);
      for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
        auto& acc = states_[i].groups[g];
        if (acc.prior_tokens == 0 || !prior_samples.has(cfg_.layers[i].name)) continue;
        const TensorView& tv = prior_samples.at(cfg_.layers[i].name);
        if (tv.dtype != Dtype::bf16 || tv.shape.size() != 2 || tv.shape[1] != cfg_.layers[i].dim) continue;
        const int take = std::min(static_cast<int>(tv.shape[0]), g_cap);
        if (take > 0) {
          std::memcpy(acc.reservoir.data(), tv.data, std::size_t(take) * cfg_.layers[i].dim * sizeof(__nv_bfloat16));
          acc.reservoir_count = take;
          acc.reservoir_seen = acc.prior_tokens;
        }
      }
    }
  }
}

std::filesystem::path Capture::block_bin_path(int group_idx, int block) const {
  return cfg_.out_dir / cfg_.group_names.at(std::size_t(group_idx)) / std::format("block_{:02d}.bin", block);
}

void Capture::ensure_block_file(int group_idx, int block) {
  const std::filesystem::path p = block_bin_path(group_idx, block);
  std::error_code ec;
  const std::uint64_t expected = block_total_bytes_[block];
  if (std::filesystem::exists(p, ec) && std::filesystem::file_size(p, ec) == expected) return;
  std::FILE* f = os::open_file_write(p);
  if (!f) throw std::runtime_error("hessian::Capture: cannot create " + p.string());
  if (std::fclose(f) != 0) throw std::runtime_error("hessian::Capture: cannot close " + p.string());
  if (expected > 0) {
    std::filesystem::resize_file(p, expected, ec);
    if (ec) throw std::runtime_error("hessian::Capture: cannot size " + p.string() + ": " + ec.message());
  }
}

void Capture::sample_reservoir(int layer_idx, int group_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                               std::span<const GroupSpan> spans, cudaStream_t stream) {
  const int g_cap = group_reservoir_cap(group_idx);
  if (g_cap <= 0 || rows <= 0) return;
  auto& acc = states_[layer_idx].groups[group_idx];
  const int dim = cfg_.layers[layer_idx].dim;
  const int chunk_end = row_offset + rows;
  const std::uint64_t salt =
      0x9e3779b97f4a7c15ull * (std::uint64_t(layer_idx + 1) * 1315423911ull + std::uint64_t(group_idx + 1));

  std::vector<int> slot_src(std::size_t(g_cap), -1);
  for (const GroupSpan& s : spans) {
    if (s.group != group_idx) continue;
    const int b = std::max(s.begin, row_offset);
    const int e = std::min(s.end, chunk_end);
    for (int r = b - row_offset; r < e - row_offset; ++r) {
      const std::uint64_t t = acc.reservoir_seen++;
      if (t < static_cast<std::uint64_t>(g_cap)) {
        slot_src[static_cast<std::size_t>(t)] = r;
        acc.reservoir_count = std::max(acc.reservoir_count, static_cast<int>(t) + 1);
      } else {
        const std::uint64_t pick = static_cast<std::uint64_t>(kernels::pcg32(salt ^ t)) % (t + 1);
        if (pick < static_cast<std::uint64_t>(g_cap)) slot_src[static_cast<std::size_t>(pick)] = r;
      }
    }
  }

  std::vector<int> src_rows, dst_slots;
  src_rows.reserve(std::size_t(g_cap));
  dst_slots.reserve(std::size_t(g_cap));
  for (int s = 0; s < g_cap; ++s) {
    if (slot_src[std::size_t(s)] >= 0) {
      src_rows.push_back(slot_src[std::size_t(s)]);
      dst_slots.push_back(s);
    }
  }
  if (src_rows.empty()) return;

  const int stage_batch =
      std::max(1, static_cast<int>((stage_floats_ * sizeof(float)) / (std::size_t(dim) * sizeof(__nv_bfloat16))));
  const int max_batch = std::min(stage_batch, max_res_rows_);
  auto* stage_bf16 = reinterpret_cast<__nv_bfloat16*>(d_stage_);
  std::vector<__nv_bfloat16> host_batch;
  for (int pos = 0; pos < static_cast<int>(src_rows.size()); pos += max_batch) {
    const int cnt = std::min(max_batch, static_cast<int>(src_rows.size()) - pos);
    TELA_CHECK(cnt <= max_res_rows_, "hessian::Capture::sample_reservoir: batch exceeds d_row_idx_ capacity");
    CUDA_CHECK(cudaMemcpyAsync(d_row_idx_, src_rows.data() + pos, std::size_t(cnt) * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    gather_rows_bf16_kernel<<<blocks_for(std::size_t(cnt) * dim, k_threads), k_threads, 0, stream>>>(
        x_dev, d_row_idx_, stage_bf16, cnt, dim);
    CUDA_CHECK(cudaGetLastError());
    host_batch.resize(std::size_t(cnt) * dim);
    CUDA_CHECK(cudaMemcpyAsync(host_batch.data(), stage_bf16, std::size_t(cnt) * dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    for (int i = 0; i < cnt; ++i) {
      std::memcpy(acc.reservoir.data() + std::size_t(dst_slots[pos + i]) * dim,
                  host_batch.data() + std::size_t(i) * dim, std::size_t(dim) * sizeof(__nv_bfloat16));
    }
  }
}

int Capture::slot_for_dim(int dim) const noexcept {
  return (slot_count_ > 1 && dim > small_dim_) ? 1 : 0;
}

void Capture::flush_gram_to_disk(int layer_idx, int group_idx, const float* d_gram, cudaStream_t stream) {
  const auto& spec = cfg_.layers[layer_idx];
  auto& st = states_[layer_idx];
  const int dim = spec.dim;
  ensure_block_file(group_idx, spec.block);

  const std::filesystem::path fpath = block_bin_path(group_idx, spec.block);
  std::fstream f(fpath, std::ios::in | std::ios::out | std::ios::binary);
  if (!f) throw std::runtime_error("hessian::Capture: cannot open " + fpath.string());

  const std::uint64_t layer_off = st.block_offset_bytes;
  auto& acc = st.groups[group_idx];
  int r = 0;
  while (r < dim) {
    const TriChunk ck = next_upper_tri_chunk(r, dim, stage_floats_);
    pack_upper_tri_chunk_kernel<<<ck.row_end - r, k_threads, 0, stream>>>(d_gram, d_stage_, dim, r, ck.row_end,
                                                                          ck.base_elem);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(h_stage_.data(), d_stage_, ck.elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    const std::streamoff byte_pos = static_cast<std::streamoff>(layer_off + ck.base_elem * sizeof(float));
    const std::streamsize byte_cnt = static_cast<std::streamsize>(ck.elems * sizeof(float));
    if (acc.file_initialized) {
      f.seekg(byte_pos, std::ios::beg);
      if (!f.read(reinterpret_cast<char*>(h_disk_buf_.data()), byte_cnt))
        throw std::runtime_error("hessian::Capture: read failed on " + fpath.string());
      parallel_for_slices(ck.elems, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i)
          h_stage_[i] = static_cast<float>(double(h_stage_[i]) + double(h_disk_buf_[i]));
      });
    } else if (acc.prior_tokens > 0) {
      f.seekg(byte_pos, std::ios::beg);
      if (!f.read(reinterpret_cast<char*>(h_disk_buf_.data()), byte_cnt))
        throw std::runtime_error("hessian::Capture: prior read failed on " + fpath.string());
      const double pt = static_cast<double>(acc.prior_tokens);
      parallel_for_slices(ck.elems, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i)
          h_stage_[i] = static_cast<float>(double(h_stage_[i]) + double(h_disk_buf_[i]) * pt);
      });
      std::size_t local_off = 0;
      for (int row = r; row < ck.row_end; ++row) {
        acc.sum_sq[row] += std::max(double(h_disk_buf_[local_off]), 0.0) * pt;
        local_off += std::size_t(dim - row);
      }
    }
    f.seekp(byte_pos, std::ios::beg);
    if (!f.write(reinterpret_cast<const char*>(h_stage_.data()), byte_cnt))
      throw std::runtime_error("hessian::Capture: write failed on " + fpath.string());
    r = ck.row_end;
  }
  acc.file_initialized = true;
  ++flush_count_;
}

void Capture::flush_slot(int slot_idx, cudaStream_t stream) {
  GramSlot& slot = slots_[std::size_t(slot_idx)];
  if (!slot.pending) return;
  const int layer_idx = slot.active_layer;
  const int group_idx = slot.active_group;
  slot.pending = false;
  slot.active_layer = -1;
  slot.active_group = -1;
  flush_gram_to_disk(layer_idx, group_idx, slot.d_gram, stream);
}

void Capture::flush_pending(cudaStream_t stream) {
  for (int s = 0; s < slot_count_; ++s) flush_slot(s, stream);
}

void Capture::record_spans(int layer_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                           std::span<const GroupSpan> spans, cudaStream_t stream) {
  if (finalized_) throw std::runtime_error("hessian::Capture: cannot record after finalize");
  if (layer_idx < 0 || layer_idx >= layer_count() || !x_dev || rows <= 0 || spans.empty()) return;
  const int dim = cfg_.layers[layer_idx].dim;
  const int chunk_end = row_offset + rows;
  const int ng = group_count();
  const int slot_idx = slot_for_dim(dim);
  GramSlot& slot = slots_[std::size_t(slot_idx)];

  std::vector<int> order;
  order.reserve(static_cast<std::size_t>(ng));
  if (slot.pending && slot.active_layer == layer_idx && slot.active_group >= 0 && slot.active_group < ng) {
    order.push_back(slot.active_group);
    for (int g = ng - 1; g >= 0; --g) {
      if (g != slot.active_group) order.push_back(g);
    }
  } else {
    for (int g = ng - 1; g >= 0; --g) order.push_back(g);
  }

  for (const int g : order) {
    int group_rows = 0;
    for (const GroupSpan& s : spans) {
      if (s.group != g) continue;
      const int b = std::max(s.begin, row_offset);
      const int e = std::min(s.end, chunk_end);
      if (e > b) group_rows += (e - b);
    }
    if (group_rows == 0) continue;

    const bool continuing = slot.pending && slot.active_layer == layer_idx && slot.active_group == g;
    if (!continuing) flush_slot(slot_idx, stream);

    bool first_span = true;
    for (const GroupSpan& s : spans) {
      if (s.group != g) continue;
      const int b = std::max(s.begin, row_offset);
      const int e = std::min(s.end, chunk_end);
      if (e <= b) continue;
      const int len = e - b;
      const __nv_bfloat16* sub_x = x_dev + std::size_t(b - row_offset) * dim;
      if (first_span) CUDA_CHECK(cudaMemsetAsync(d_sum_sq_, 0, std::size_t(dim) * sizeof(double), stream));
      const float beta = (first_span && !continuing) ? 0.0f : 1.0f;
      launch_gram_gemm(sub_x, slot.d_gram, dim, len, beta, d_blas_ws_, blas_ws_bytes_, stream);
      accum_sum_sq_f64_kernel<<<blocks_for(std::size_t(dim), k_threads), k_threads, 0, stream>>>(sub_x, d_sum_sq_, len,
                                                                                                 dim);
      CUDA_CHECK(cudaGetLastError());
      first_span = false;
    }
    slot.active_layer = layer_idx;
    slot.active_group = g;
    slot.pending = true;

    CUDA_CHECK(cudaMemcpyAsync(h_sum_sq_.data(), d_sum_sq_, std::size_t(dim) * sizeof(double), cudaMemcpyDeviceToHost,
                               stream));
    gpu::sync_download(stream);
    auto& acc = states_[layer_idx].groups[g];
    for (int c = 0; c < dim; ++c) acc.sum_sq[c] += h_sum_sq_[c];
    acc.tokens += static_cast<std::uint64_t>(group_rows);
    sample_reservoir(layer_idx, g, x_dev, rows, row_offset, spans, stream);
  }
}

void Capture::finalize_group(int group_idx) {
  bool any_tokens = false;
  int max_block = -1;
  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    if (states_[i].groups[group_idx].tokens > 0) {
      any_tokens = true;
      max_block = std::max(max_block, cfg_.layers[i].block);
    }
  }
  if (!any_tokens) return;

  nlohmann::json manifest;
  manifest["clips"] = prior_clips_[group_idx] + cfg_.clips;
  manifest["blocks"] = max_block + 1;
  manifest["layers"] = nlohmann::json::array();

  std::vector<std::pair<std::string, std::vector<__nv_bfloat16>>> rms_storage;
  std::vector<std::pair<std::string, TensorView>> rms_views;
  rms_storage.reserve(cfg_.layers.size());
  rms_views.reserve(cfg_.layers.size());

  std::vector<std::pair<std::string, std::vector<float>>> tri_storage;
  std::vector<std::pair<std::string, TensorView>> tri_views;

  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    const auto& spec = cfg_.layers[i];
    auto& st = states_[i];
    auto& acc = st.groups[group_idx];
    if (acc.tokens == 0) continue;

    const int dim = spec.dim;
    const double inv_n = 1.0 / static_cast<double>(acc.tokens);
    const std::filesystem::path fpath = block_bin_path(group_idx, spec.block);
    std::fstream f(fpath, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) throw std::runtime_error("hessian::Capture::finalize: cannot open " + fpath.string());

    double max_rel_err = 0.0;
    std::vector<float> full_tri;
    if (cfg_.save_safetensors) full_tri.resize(upper_tri_elems(dim));

    int r = 0;
    while (r < dim) {
      const TriChunk ck = next_upper_tri_chunk(r, dim, stage_floats_);
      const std::streamoff byte_pos = static_cast<std::streamoff>(st.block_offset_bytes + ck.base_elem * sizeof(float));
      const std::streamsize byte_cnt = static_cast<std::streamsize>(ck.elems * sizeof(float));
      f.seekg(byte_pos, std::ios::beg);
      if (!f.read(reinterpret_cast<char*>(h_stage_.data()), byte_cnt))
        throw std::runtime_error("hessian::Capture::finalize: read failed");
      const bool needs_scale = acc.file_initialized;
      if (needs_scale) {
        parallel_for_slices(ck.elems, [&](std::size_t begin, std::size_t end) {
          for (std::size_t j = begin; j < end; ++j) h_stage_[j] = static_cast<float>(double(h_stage_[j]) * inv_n);
        });
      }

      std::size_t local_off = 0;
      for (int row = r; row < ck.row_end; ++row) {
        const double h_diag = std::max(double(h_stage_[local_off]), 0.0);
        if (!needs_scale) acc.sum_sq[row] = h_diag * static_cast<double>(acc.tokens);
        const double h_rms = std::sqrt(h_diag);
        const double ref_rms = std::sqrt(std::max(acc.sum_sq[row] * inv_n, 0.0));
        if (ref_rms > 1e-7) max_rel_err = std::max(max_rel_err, std::fabs(h_rms - ref_rms) / ref_rms);
        local_off += std::size_t(dim - row);
      }

      if (cfg_.save_safetensors)
        std::memcpy(full_tri.data() + ck.base_elem, h_stage_.data(), ck.elems * sizeof(float));
      if (needs_scale) {
        f.seekp(byte_pos, std::ios::beg);
        if (!f.write(reinterpret_cast<const char*>(h_stage_.data()), byte_cnt))
          throw std::runtime_error("hessian::Capture::finalize: write failed");
      }
      r = ck.row_end;
    }

    acc.diag_rms_rel_err = max_rel_err;
    manifest["layers"].push_back({
        {"name", spec.name},
        {"file", std::format("block_{:02d}.bin", spec.block)},
        {"offset", st.block_offset_bytes},
        {"dim", dim},
        {"tokens", acc.tokens},
        {"diag_rms_rel_err", max_rel_err},
    });

    std::vector<__nv_bfloat16> rms_bf16(static_cast<std::size_t>(dim));
    for (int c = 0; c < dim; ++c)
      rms_bf16[c] = __float2bfloat16_rn(static_cast<float>(std::sqrt(std::max(acc.sum_sq[c] * inv_n, 0.0))));
    rms_storage.emplace_back(spec.name, std::move(rms_bf16));
    if (cfg_.save_safetensors) tri_storage.emplace_back(spec.name, std::move(full_tri));
  }

  const std::filesystem::path gdir = cfg_.out_dir / cfg_.group_names[group_idx];
  {
    const std::filesystem::path mp = gdir / "manifest.json";
    const std::string body = manifest.dump(2) + '\n';
    std::FILE* mf = os::open_file_write(mp);
    const bool ok = mf != nullptr && std::fwrite(body.data(), 1, body.size(), mf) == body.size();
    const bool closed = mf == nullptr || std::fclose(mf) == 0;
    if (!ok || !closed) throw std::runtime_error("hessian::Capture::finalize: cannot write manifest.json");
  }

  for (const auto& [name, vec] : rms_storage) {
    rms_views.emplace_back(name, TensorView{.dtype = Dtype::bf16,
                                            .shape = {static_cast<std::int64_t>(vec.size())},
                                            .data = reinterpret_cast<const std::byte*>(vec.data()),
                                            .bytes = vec.size() * sizeof(__nv_bfloat16)});
  }
  write_safetensors(gdir / cfg_.scales_filename, rms_views);

  if (cfg_.save_safetensors && !tri_storage.empty()) {
    for (const auto& [name, vec] : tri_storage) {
      tri_views.emplace_back(name, TensorView{.dtype = Dtype::f32,
                                              .shape = {static_cast<std::int64_t>(vec.size())},
                                              .data = reinterpret_cast<const std::byte*>(vec.data()),
                                              .bytes = vec.size() * sizeof(float)});
    }
    write_safetensors(gdir / "hessians_upper.safetensors", tri_views);
  }

  if (group_reservoir_cap(group_idx) > 0) {
    std::vector<std::pair<std::string, TensorView>> sample_views;
    for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
      const auto& acc = states_[i].groups[group_idx];
      if (acc.reservoir_count <= 0) continue;
      const int dim = cfg_.layers[i].dim;
      sample_views.emplace_back(cfg_.layers[i].name,
                                TensorView{.dtype = Dtype::bf16,
                                           .shape = {static_cast<std::int64_t>(acc.reservoir_count),
                                                     static_cast<std::int64_t>(dim)},
                                           .data = reinterpret_cast<const std::byte*>(acc.reservoir.data()),
                                           .bytes = std::size_t(acc.reservoir_count) * dim * sizeof(__nv_bfloat16)});
    }
    if (!sample_views.empty()) write_safetensors(gdir / "act_samples.safetensors", sample_views);
  }
}

void Capture::write_root_act_scales() {
  const int ng = group_count();
  const float lam = std::max(cfg_.root_scales_lambda, 0.0f);
  const float beta = lam / (1.0f + lam);
  std::vector<std::pair<std::string, std::vector<__nv_bfloat16>>> storage;
  storage.reserve(cfg_.layers.size());
  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    const int dim = cfg_.layers[i].dim;
    const auto& g0 = states_[i].groups[0];
    if (ng >= 2 && g0.tokens > 0 && states_[i].groups[1].tokens > 0) {
      const auto& g1 = states_[i].groups[1];
      std::vector<double> diag_v(static_cast<std::size_t>(dim)), diag_a(static_cast<std::size_t>(dim));
      const double inv_v = 1.0 / static_cast<double>(g0.tokens);
      const double inv_a = 1.0 / static_cast<double>(g1.tokens);
      for (int c = 0; c < dim; ++c) {
        diag_v[c] = g0.sum_sq[c] * inv_v;
        diag_a[c] = g1.sum_sq[c] * inv_a;
      }
      storage.emplace_back(cfg_.layers[i].name, build_av_act_scales(diag_v, diag_a, beta, 6.0f));
      continue;
    }
    for (int g = 0; g < ng; ++g) {
      const auto& acc = states_[i].groups[g];
      if (acc.tokens == 0) continue;
      const double inv_n = 1.0 / static_cast<double>(acc.tokens);
      std::vector<__nv_bfloat16> rms(static_cast<std::size_t>(dim));
      for (int c = 0; c < dim; ++c)
        rms[c] = __float2bfloat16_rn(static_cast<float>(std::sqrt(std::max(acc.sum_sq[c] * inv_n, 0.0))));
      storage.emplace_back(cfg_.layers[i].name, std::move(rms));
      break;
    }
  }
  if (storage.empty()) return;
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(storage.size());
  for (const auto& [name, vec] : storage) {
    views.emplace_back(name, TensorView{.dtype = Dtype::bf16,
                                        .shape = {static_cast<std::int64_t>(vec.size())},
                                        .data = reinterpret_cast<const std::byte*>(vec.data()),
                                        .bytes = vec.size() * sizeof(__nv_bfloat16)});
  }
  write_safetensors(cfg_.out_dir / cfg_.scales_filename, views);
}

void Capture::finalize(cudaStream_t stream) {
  if (finalized_) return;
  flush_pending(stream);
  for (int g = 0; g < group_count(); ++g) finalize_group(g);
  write_root_act_scales();

  if (cfg_.reservoir_tokens > 0) {
    std::vector<std::pair<std::string, std::vector<__nv_bfloat16>>> combined;
    std::vector<std::pair<std::string, TensorView>> views;
    combined.reserve(cfg_.layers.size());
    for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
      const int dim = cfg_.layers[i].dim;
      const int total = reservoir_filled(static_cast<int>(i));
      if (total <= 0) continue;
      std::vector<__nv_bfloat16> buf(std::size_t(total) * dim);
      std::size_t off = 0;
      for (const auto& acc : states_[i].groups) {
        if (acc.reservoir_count <= 0) continue;
        const std::size_t elems = std::size_t(acc.reservoir_count) * dim;
        std::memcpy(buf.data() + off, acc.reservoir.data(), elems * sizeof(__nv_bfloat16));
        off += elems;
      }
      combined.emplace_back(cfg_.layers[i].name, std::move(buf));
    }
    views.reserve(combined.size());
    for (std::size_t k = 0; k < combined.size(); ++k) {
      const auto& [name, vec] = combined[k];
      int dim = 0;
      for (const auto& l : cfg_.layers) {
        if (l.name == name) { dim = l.dim; break; }
      }
      const int rows = dim > 0 ? static_cast<int>(vec.size() / std::size_t(dim)) : 0;
      views.emplace_back(name, TensorView{.dtype = Dtype::bf16,
                                          .shape = {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(dim)},
                                          .data = reinterpret_cast<const std::byte*>(vec.data()),
                                          .bytes = vec.size() * sizeof(__nv_bfloat16)});
    }
    if (!views.empty()) {
      const std::array<std::pair<std::string, std::string>, 1> meta = {{{"stratified", "true"}}};
      write_safetensors(cfg_.out_dir / "act_samples.safetensors", views, meta);
    }
  }
  finalized_ = true;
}

LayerStats Capture::stats(int layer_idx, int group_idx) const {
  const auto& acc = states_.at(std::size_t(layer_idx)).groups.at(std::size_t(group_idx));
  return LayerStats{.tokens = acc.tokens, .diag_rms_rel_err = acc.diag_rms_rel_err};
}

const std::vector<__nv_bfloat16>& Capture::reservoir(int layer_idx, int group_idx) const {
  return states_.at(std::size_t(layer_idx)).groups.at(std::size_t(group_idx)).reservoir;
}

int Capture::reservoir_filled(int layer_idx) const {
  int total = 0;
  for (const auto& acc : states_.at(std::size_t(layer_idx)).groups) total += acc.reservoir_count;
  return total;
}

int Capture::reservoir_filled(int layer_idx, int group_idx) const {
  return states_.at(std::size_t(layer_idx)).groups.at(std::size_t(group_idx)).reservoir_count;
}

}
