#include "models/h3/adaln_prune.h"

#include "core/cast.cuh"
#include "models/common/quantize.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::model {
namespace {

constexpr int k_svd_subspace = 16;
constexpr int k_svd_power_iters = 8;
constexpr int k_project_chunk_rows = 256;
constexpr int k_project_parallel_min_rows = 4096;
constexpr int k_max_worker_threads = 16;
constexpr int k_convrot_precomputed_gs = 64;

double silu(double x) noexcept { return x / (1.0 + std::exp(-x)); }

double dot_f32_f64(const float* a, const float* b, int n) noexcept {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  int j = 0;
  for (; j + 4 <= n; j += 4) {
    s0 += double(a[j + 0]) * double(b[j + 0]);
    s1 += double(a[j + 1]) * double(b[j + 1]);
    s2 += double(a[j + 2]) * double(b[j + 2]);
    s3 += double(a[j + 3]) * double(b[j + 3]);
  }
  for (; j < n; ++j) s0 += double(a[j]) * double(b[j]);
  return (s0 + s1) + (s2 + s3);
}

void rotate_basis(float* mu, float* v8, int group_size) {
  quant::convrot_inplace(mu, k_time_out_dim, group_size);
  for (int c = 0; c < curve_dim; ++c) {
    quant::convrot_inplace(v8 + std::size_t(c) * k_time_out_dim, k_time_out_dim, group_size);
  }
}

template <class Fn>
void run_parallel(int count, int min_parallel_count, int align_step, Fn&& fn) {
  if (count <= 0) return;
  const unsigned hw = std::thread::hardware_concurrency();
  const int workers = count >= min_parallel_count ? std::min(k_max_worker_threads, std::max(1, int(hw))) : 1;
  if (workers <= 1) {
    fn(0, count);
    return;
  }
  std::exception_ptr first_err;
  std::mutex err_mu;
  {
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<std::size_t>(workers));
    const int base_span = (count + workers - 1) / workers;
    const int step = align_step > 1 ? ((base_span + align_step - 1) / align_step) * align_step : base_span;
    for (int t = 0; t < workers; ++t) {
      const int begin = t * step;
      if (begin >= count) break;
      const int end = std::min(count, begin + step);
      pool.emplace_back([&, begin, end] {
        try {
          fn(begin, end);
        } catch (...) {
          std::lock_guard<std::mutex> lock(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

std::vector<double> eval_time_embeddings(const Safetensors& file, std::string_view root,
                                         const std::filesystem::path& path) {
  const std::string pfx(root);
  auto load_f32 = [&](std::string_view suffix, std::initializer_list<std::int64_t> shape) {
    const std::string key = pfx + std::string(suffix);
    expect_float(file, key, shape);
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= static_cast<std::size_t>(d);
    std::vector<float> out(elems);
    read_into(file, key, out.data(), elems);
    for (float x : out) {
      if (!std::isfinite(x)) throw std::runtime_error(path.string() + ": non-finite value in " + key);
    }
    return out;
  };
  const std::vector<float> w_in = load_f32("time_embedder.proj_in.weight", {k_time_hidden_dim, k_time_freq_dim});
  const std::vector<float> b_in = load_f32("time_embedder.proj_in.bias", {k_time_hidden_dim});
  const std::vector<float> w_out = load_f32("time_embedder.proj_out.weight", {k_time_out_dim, k_time_hidden_dim});
  const std::vector<float> b_out = load_f32("time_embedder.proj_out.bias", {k_time_out_dim});

  constexpr int k_half = k_time_freq_dim / 2;
  std::array<double, k_half> freqs{};
  const double log_max = std::log(10000.0);
  for (int j = 0; j < k_half; ++j) freqs[static_cast<std::size_t>(j)] = std::exp(-log_max * double(j) / double(k_half));

  constexpr int k_tile = 16;
  std::vector<double> emb_out(std::size_t(curve_rows) * k_time_out_dim, 0.0);
  run_parallel(curve_rows, 64, k_tile, [&](int k_begin, int k_end) {
    std::array<double, k_time_freq_dim> sin_emb{};
    std::vector<double> h1(std::size_t(k_time_hidden_dim) * k_tile, 0.0);
    for (int kb = k_begin; kb < k_end; kb += k_tile) {
      const int kn = std::min(k_tile, k_end - kb);
      for (int r = 0; r < kn; ++r) {
        const double t = double(kb + r) / double(curve_rows - 1);
        for (int j = 0; j < k_half; ++j) {
          const double ang = t * freqs[static_cast<std::size_t>(j)];
          sin_emb[static_cast<std::size_t>(j)] = std::cos(ang);
          sin_emb[static_cast<std::size_t>(k_half + j)] = std::sin(ang);
        }
        for (int m = 0; m < k_time_hidden_dim; ++m) {
          const float* wm = w_in.data() + std::size_t(m) * k_time_freq_dim;
          double acc = double(b_in[static_cast<std::size_t>(m)]);
          for (int j = 0; j < k_time_freq_dim; ++j) acc += sin_emb[static_cast<std::size_t>(j)] * double(wm[j]);
          h1[std::size_t(m) * k_tile + r] = silu(acc);
        }
      }
      for (int d = 0; d < k_time_out_dim; ++d) {
        const float* wd = w_out.data() + std::size_t(d) * k_time_hidden_dim;
        const double bd = double(b_out[static_cast<std::size_t>(d)]);
        double acc[k_tile];
        for (int r = 0; r < k_tile; ++r) acc[r] = bd;
        for (int m = 0; m < k_time_hidden_dim; ++m) {
          const double wv = double(wd[m]);
          if (wv == 0.0) continue;
          const double* hm = h1.data() + std::size_t(m) * k_tile;
          for (int r = 0; r < k_tile; ++r) acc[r] += hm[r] * wv;
        }
        for (int r = 0; r < kn; ++r) emb_out[std::size_t(kb + r) * k_time_out_dim + d] = silu(acc[r]);
      }
    }
  });
  for (double x : emb_out) {
    if (!std::isfinite(x)) throw std::runtime_error(path.string() + ": non-finite value in time_embedder");
  }
  return emb_out;
}

void orthonormalize_mgs2(std::vector<double>& q, int rows, int cols) {
  auto dot_col = [&](int a, int b) {
    const double* pa = q.data() + std::size_t(a) * rows;
    const double* pb = q.data() + std::size_t(b) * rows;
    double s = 0.0;
    for (int r = 0; r < rows; ++r) s += pa[r] * pb[r];
    return s;
  };
  auto project_out = [&](int c) {
    double* dst = q.data() + std::size_t(c) * rows;
    for (int pass = 0; pass < 2; ++pass) {
      for (int p = 0; p < c; ++p) {
        const double* src = q.data() + std::size_t(p) * rows;
        const double proj = dot_col(p, c);
        for (int r = 0; r < rows; ++r) dst[r] -= proj * src[r];
      }
    }
  };
  double max_col_norm = 0.0;
  for (int c = 0; c < cols; ++c) max_col_norm = std::max(max_col_norm, std::sqrt(dot_col(c, c)));
  const double tol = 1e-12 * max_col_norm;
  for (int c = 0; c < cols; ++c) {
    project_out(c);
    double norm = std::sqrt(dot_col(c, c));
    if (norm <= tol) {
      double* dst = q.data() + std::size_t(c) * rows;
      for (int cand = 0; cand < rows; ++cand) {
        std::fill_n(dst, rows, 0.0);
        dst[(c + cand) % rows] = 1.0;
        project_out(c);
        norm = std::sqrt(dot_col(c, c));
        if (norm > 0.5) break;
      }
    }
    const double inv = norm > 0.0 ? (1.0 / norm) : 0.0;
    double* dst = q.data() + std::size_t(c) * rows;
    for (int r = 0; r < rows; ++r) dst[r] *= inv;
  }
}

void jacobi_sym_eigen(double (&a)[k_svd_subspace][k_svd_subspace], double (&v)[k_svd_subspace][k_svd_subspace]) {
  for (int i = 0; i < k_svd_subspace; ++i)
    for (int j = 0; j < k_svd_subspace; ++j) v[i][j] = (i == j) ? 1.0 : 0.0;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double max_off = 0.0, max_diag = 0.0;
    for (int i = 0; i < k_svd_subspace; ++i) {
      max_diag = std::max(max_diag, std::fabs(a[i][i]));
      for (int j = i + 1; j < k_svd_subspace; ++j) max_off = std::max(max_off, std::fabs(a[i][j]));
    }
    if (max_off == 0.0 || max_off <= 1e-15 * max_diag) break;
    for (int p = 0; p < k_svd_subspace; ++p) {
      for (int q = p + 1; q < k_svd_subspace; ++q) {
        const double apq = a[p][q];
        if (std::fabs(apq) <= 1e-16 * max_diag) continue;
        const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
        const double t = std::copysign(1.0 / (std::fabs(tau) + std::hypot(1.0, tau)), tau);
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;
        for (int k = 0; k < k_svd_subspace; ++k) {
          if (k == p || k == q) continue;
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = a[p][k] = c * akp - s * akq;
          a[k][q] = a[q][k] = s * akp + c * akq;
        }
        const double app = a[p][p], aqq = a[q][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = a[q][p] = 0.0;
        for (int k = 0; k < k_svd_subspace; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
}

void subspace_iteration(const std::vector<double>& ec, std::vector<double>& q, std::vector<double>& b) {
  q.resize(std::size_t(k_svd_subspace) * curve_rows);
  for (int c = 0; c < k_svd_subspace; ++c) {
    for (int k = 0; k < curve_rows; ++k) {
      q[std::size_t(c) * curve_rows + k] =
          std::cos(std::numbers::pi * (double(c) + 0.5) * (double(k) + 0.5) / double(curve_rows));
    }
  }
  orthonormalize_mgs2(q, curve_rows, k_svd_subspace);

  b.resize(std::size_t(k_svd_subspace) * k_time_out_dim);
  std::vector<double> z(std::size_t(k_svd_subspace) * curve_rows);
  auto project_b = [&] {
    std::fill(b.begin(), b.end(), 0.0);
    for (int c = 0; c < k_svd_subspace; ++c) {
      double* bc = b.data() + std::size_t(c) * k_time_out_dim;
      const double* qc = q.data() + std::size_t(c) * curve_rows;
      for (int k = 0; k < curve_rows; ++k) {
        const double qv = qc[k];
        const double* row = ec.data() + std::size_t(k) * k_time_out_dim;
        for (int d = 0; d < k_time_out_dim; ++d) bc[d] += qv * row[d];
      }
    }
  };
  for (int iter = 0; iter < k_svd_power_iters; ++iter) {
    project_b();
    for (int k = 0; k < curve_rows; ++k) {
      const double* row = ec.data() + std::size_t(k) * k_time_out_dim;
      for (int c = 0; c < k_svd_subspace; ++c) {
        const double* bc = b.data() + std::size_t(c) * k_time_out_dim;
        double acc = 0.0;
        for (int d = 0; d < k_time_out_dim; ++d) acc += row[d] * bc[d];
        z[std::size_t(c) * curve_rows + k] = acc;
      }
    }
    orthonormalize_mgs2(z, curve_rows, k_svd_subspace);
    q.swap(z);
  }
  project_b();
}

void extract_rank8_basis(const std::vector<double>& q, const std::vector<double>& b,
                         const std::filesystem::path& path, UnprunedAdaln& out) {
  double gram[k_svd_subspace][k_svd_subspace]{};
  double eigvec[k_svd_subspace][k_svd_subspace]{};
  for (int i = 0; i < k_svd_subspace; ++i) {
    const double* bi = b.data() + std::size_t(i) * k_time_out_dim;
    for (int j = i; j < k_svd_subspace; ++j) {
      const double* bj = b.data() + std::size_t(j) * k_time_out_dim;
      double acc = 0.0;
      for (int d = 0; d < k_time_out_dim; ++d) acc += bi[d] * bj[d];
      if (!std::isfinite(acc)) throw std::runtime_error(path.string() + ": non-finite value in time_embedder SVD");
      gram[i][j] = gram[j][i] = acc;
    }
  }
  jacobi_sym_eigen(gram, eigvec);

  std::array<int, k_svd_subspace> ord{};
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int i, int j) { return gram[i][i] > gram[j][j]; });

  const double s0_sq = gram[ord[0]][ord[0]];
  const double s0 = s0_sq > 0.0 ? std::sqrt(s0_sq) : 0.0;
  if (s0 == 0.0) return;

  std::array<double, curve_rows> u_col{};
  for (int c = 0; c < curve_dim; ++c) {
    const int idx = ord[static_cast<std::size_t>(c)];
    const double s_c = gram[idx][idx] > 0.0 ? std::sqrt(gram[idx][idx]) : 0.0;
    if (s_c <= 1e-12 * s0) continue;
    int max_k = 0;
    for (int k = 0; k < curve_rows; ++k) {
      double u_val = 0.0;
      for (int p = 0; p < k_svd_subspace; ++p) u_val += q[std::size_t(p) * curve_rows + k] * eigvec[p][idx];
      u_col[static_cast<std::size_t>(k)] = u_val;
      if (std::fabs(u_val) > std::fabs(u_col[static_cast<std::size_t>(max_k)])) max_k = k;
    }
    const double sign = u_col[static_cast<std::size_t>(max_k)] < 0.0 ? -1.0 : 1.0;
    const double inv_s = sign / s_c;
    for (int k = 0; k < curve_rows; ++k)
      out.table[std::size_t(k) * curve_dim + c] = static_cast<float>(sign * u_col[static_cast<std::size_t>(k)] * s_c);
    for (int d = 0; d < k_time_out_dim; ++d) {
      double v_val = 0.0;
      for (int p = 0; p < k_svd_subspace; ++p) v_val += eigvec[p][idx] * b[std::size_t(p) * k_time_out_dim + d];
      out.v8[std::size_t(c) * k_time_out_dim + d] = static_cast<float>(v_val * inv_s);
    }
  }
}

struct AdalnLayerInfo {
  const TensorView* weight = nullptr;
  int convrot_groupsize = 0;
};

AdalnLayerInfo inspect_adaln_layer(const Safetensors& file, const std::filesystem::path& path,
                                   std::string_view tensor_prefix, int rows, std::vector<float>* scales_out) {
  if (rows <= 0) throw std::invalid_argument("unpruned adaln: rows must be positive");
  const std::string pfx(tensor_prefix);
  const std::string w_key = pfx + ".weight";
  const TensorView& wv = file.at(w_key);
  const std::int64_t w_shape[2] = {rows, k_time_out_dim};
  int convrot_gs = 0;
  if (is_float_dtype(wv.dtype)) {
    expect_float(file, w_key, w_shape);
  } else if (wv.dtype == Dtype::i8) {
    expect_tensor(file, w_key, Dtype::i8, w_shape);
    std::vector<float> local_scales;
    std::vector<float>& sc = scales_out ? *scales_out : local_scales;
    sc.resize(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(file, tensor_prefix, rows, sc.data());
    if (quant::has_comfy_quant(file, tensor_prefix)) {
      convrot_gs = quant::read_int8_convrot_groupsize(file, tensor_prefix, k_time_out_dim);
    }
  } else {
    throw std::runtime_error(path.string() + ": " + w_key + " has unsupported dtype " + dtype_name(wv.dtype));
  }
  expect_float(file, pfx + ".bias", {rows});
  return {&wv, convrot_gs};
}

void decode_row(Dtype dtype, const std::byte* src, float* dst) noexcept {
  if (dtype == Dtype::bf16) {
    for (int j = 0; j < k_time_out_dim; ++j) {
      std::uint16_t raw = 0;
      std::memcpy(&raw, src + std::size_t(j) * 2, 2);
      dst[j] = bits_to_f32(std::uint32_t(raw) << 16);
    }
  } else if (dtype == Dtype::f16) {
    for (int j = 0; j < k_time_out_dim; ++j) {
      __half h{};
      std::memcpy(&h, src + std::size_t(j) * 2, 2);
      dst[j] = to_f32(h);
    }
  } else if (dtype == Dtype::f32) {
    std::memcpy(dst, src, std::size_t(k_time_out_dim) * sizeof(float));
  } else {
    for (int j = 0; j < k_time_out_dim; ++j) dst[j] = static_cast<float>(static_cast<std::int8_t>(src[j]));
  }
}

}

std::shared_ptr<const UnprunedAdaln> build_unpruned_adaln(const Safetensors& file, std::string_view root,
                                                          const std::filesystem::path& path) {
  const std::string pfx(root);
  if (file.has(pfx + "adaln_t_table") || !file.has(pfx + "time_embedder.proj_in.weight")) return nullptr;

  std::vector<double> emb = eval_time_embeddings(file, root, path);
  auto out = std::make_shared<UnprunedAdaln>();
  std::vector<double> mu64(static_cast<std::size_t>(k_time_out_dim), 0.0);
  for (int k = 0; k < curve_rows; ++k) {
    const double* row = emb.data() + std::size_t(k) * k_time_out_dim;
    for (int d = 0; d < k_time_out_dim; ++d) mu64[static_cast<std::size_t>(d)] += row[d];
  }
  const double inv_rows = 1.0 / double(curve_rows);
  for (int d = 0; d < k_time_out_dim; ++d) {
    mu64[static_cast<std::size_t>(d)] *= inv_rows;
    out->mu[static_cast<std::size_t>(d)] = static_cast<float>(mu64[static_cast<std::size_t>(d)]);
  }
  for (int k = 0; k < curve_rows; ++k) {
    double* row = emb.data() + std::size_t(k) * k_time_out_dim;
    for (int d = 0; d < k_time_out_dim; ++d) row[d] -= mu64[static_cast<std::size_t>(d)];
  }

  std::vector<double> q, b;
  subspace_iteration(emb, q, b);
  extract_rank8_basis(q, b, path, *out);

  out->mu_rot64 = out->mu;
  out->v8_rot64 = out->v8;
  rotate_basis(out->mu_rot64.data(), out->v8_rot64.data(), k_convrot_precomputed_gs);
  return out;
}

void validate_unpruned_adaln_layer(const Safetensors& file, const std::filesystem::path& path,
                                   std::string_view tensor_prefix, int rows) {
  (void)inspect_adaln_layer(file, path, tensor_prefix, rows, nullptr);
}

ProjectedAdaln project_unpruned_adaln(const UnprunedAdaln& basis, const Safetensors& file,
                                      const std::filesystem::path& path, std::string_view tensor_prefix, int rows) {
  std::vector<float> row_scales;
  const AdalnLayerInfo info = inspect_adaln_layer(file, path, tensor_prefix, rows, &row_scales);
  const TensorView& wv = *info.weight;
  const Dtype dtype = wv.dtype;
  const std::size_t row_bytes = wv.bytes / static_cast<std::size_t>(rows);
  const ByteSource w_src = file.slice(wv);

  std::vector<float> bias_in(static_cast<std::size_t>(rows));
  read_into(file, std::string(tensor_prefix) + ".bias", bias_in.data(), bias_in.size());

  std::vector<float> custom_mu, custom_v8;
  const float* mu_ptr = basis.mu.data();
  const float* v8_ptr = basis.v8.data();
  if (info.convrot_groupsize == k_convrot_precomputed_gs) {
    mu_ptr = basis.mu_rot64.data();
    v8_ptr = basis.v8_rot64.data();
  } else if (info.convrot_groupsize > 0) {
    custom_mu.assign(basis.mu.begin(), basis.mu.end());
    custom_v8.assign(basis.v8.begin(), basis.v8.end());
    rotate_basis(custom_mu.data(), custom_v8.data(), info.convrot_groupsize);
    mu_ptr = custom_mu.data();
    v8_ptr = custom_v8.data();
  }

  std::array<const float*, curve_dim + 1> vecs{};
  vecs[0] = mu_ptr;
  for (int c = 0; c < curve_dim; ++c) vecs[static_cast<std::size_t>(c + 1)] = v8_ptr + std::size_t(c) * k_time_out_dim;

  ProjectedAdaln out;
  out.weight.resize(std::size_t(rows) * curve_dim);
  out.bias.resize(static_cast<std::size_t>(rows));

  run_parallel(rows, k_project_parallel_min_rows, 16, [&](int r_begin, int r_end) {
    std::vector<std::byte> chunk(std::size_t(std::min(k_project_chunk_rows, r_end - r_begin)) * row_bytes);
    std::array<float, k_time_out_dim> row_f32{};
    for (int rb = r_begin; rb < r_end; rb += k_project_chunk_rows) {
      const int rn = std::min(k_project_chunk_rows, r_end - rb);
      const std::size_t byte_off = std::size_t(rb) * row_bytes;
      const std::size_t byte_len = std::size_t(rn) * row_bytes;
      if (w_src.file) w_src.file->read_cached(w_src.offset_bytes + byte_off, chunk.data(), byte_len);
      else std::memcpy(chunk.data(), w_src.ptr() + byte_off, byte_len);

      for (int i = 0; i < rn; ++i) {
        const int r = rb + i;
        decode_row(dtype, chunk.data() + std::size_t(i) * row_bytes, row_f32.data());
        double dots[curve_dim + 1];
        for (int b = 0; b <= curve_dim; ++b) {
          dots[b] = dot_f32_f64(row_f32.data(), vecs[static_cast<std::size_t>(b)], k_time_out_dim);
        }
        if (dtype == Dtype::i8) {
          const double sc = double(row_scales[static_cast<std::size_t>(r)]);
          for (int b = 0; b <= curve_dim; ++b) dots[b] *= sc;
        }
        const float b_shifted = static_cast<float>(double(bias_in[static_cast<std::size_t>(r)]) + dots[0]);
        out.bias[static_cast<std::size_t>(r)] = __bfloat162float(__float2bfloat16_rn(b_shifted));
        __nv_bfloat16* w_dst = out.weight.data() + std::size_t(r) * curve_dim;
        for (int c = 0; c < curve_dim; ++c) w_dst[c] = __float2bfloat16_rn(static_cast<float>(dots[c + 1]));
      }
    }
  });
  return out;
}

void reject_adaln_loras(const lora::Stack& stack, const std::filesystem::path& checkpoint) {
  auto check_key = [&](std::string_view key) {
    for (lora::Apply apply : {lora::Apply::fold, lora::Apply::branch}) {
      if (lora::has_entries(stack, apply, key) || lora::has_bias_entries(stack, apply, key)) {
        throw std::runtime_error(
            (checkpoint.empty() ? std::string("unpruned H3 checkpoint") : checkpoint.string()) + ": LoRA targets " +
            std::string(key) +
            ", which requires a pruned H3 checkpoint (LoRAs targeting attn/mlp/head work on unpruned checkpoints)");
      }
    }
  };
  for (int i = 0; i < block_count; ++i)
    check_key("diffusion_model.blocks." + std::to_string(i) + ".adaln_proj.linear");
  check_key("diffusion_model.final_layer.adaln_proj.linear");
}

}
