#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"
#include "kernels/common/launch.cuh"

#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::attn {
namespace {

std::size_t strided_span_bytes(int rows, long long stride, int heads) {
  return (std::size_t(rows - 1) * std::size_t(stride) + std::size_t(heads) * head_dim) * sizeof(__nv_bfloat16);
}

void note_attn_sinks_fp8_fallback(const char* reason) {
  static std::atomic<std::uint64_t> seen_epoch{0};
  perf::state().note_once(seen_epoch, "attn_sinks_fp8_fallback", reason);
}

void attend_routed(const Args& args, const Plan& plan, const Source& src, cudaStream_t stream) {
  if (args.path != Path::mma_int8 && args.path != Path::mma_fp8 && args.path != Path::mma_fp4)
    throw std::runtime_error("attend: Spark plans run on mma_int8, mma_fp8, or mma_fp4 only");
  const std::size_t need = spark_bytes(args.rows, args.heads);
  if (args.workspace_bytes < need) throw std::runtime_error("attend: workspace smaller than workspace_bytes()");
  const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * head_dim * 2;
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * head_dim * 2;
  if (overlaps(args.workspace, need, args.qkv, qkv_bytes))
    throw std::runtime_error("attend: routed workspace overlaps qkv");
  if (overlaps(args.out, out_bytes, args.qkv, qkv_bytes) || overlaps(args.out, out_bytes, args.workspace, need))
    throw std::runtime_error("attend: routed out overlaps qkv or workspace");
  const SparkArgs spark{.rows = args.rows, .heads = args.heads, .video_tokens = plan.sparse_rows, .topk = plan.topk,
                        .query_permutation = plan.query_permutation, .key_permutation = plan.key_permutation};
  spark::run_spark_ordered(src, spark, plan.order, args.workspace, args.out, args.path, stream);
}

}

Source source(const Args& args, int queries) {
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  const long long q_width = 1LL * args.heads * head_dim;
  const long long kv_width = 1LL * eff_kv_heads * head_dim;
  if (args.q != nullptr) {
    const long long q_stride = args.q_row_stride > 0 ? args.q_row_stride : q_width;
    const long long kv_stride = args.kv_row_stride > 0 ? args.kv_row_stride : kv_width;
    return {.q = args.q, .k = args.k, .v = args.v, .row_stride = q_stride, .head_stride = head_dim,
            .input = Input::normed, .q_norm = nullptr, .k_norm = nullptr, .rope = nullptr, .eps = 0.f,
            .queries = queries, .reuse_tail = false, .kv_row_stride = kv_stride};
  }
  return {.q = args.qkv, .k = args.qkv + q_width, .v = args.qkv + 2 * q_width, .row_stride = 3 * q_width,
          .head_stride = head_dim, .input = Input::qkv, .q_norm = args.q_norm, .k_norm = args.k_norm,
          .rope = args.rope, .eps = args.eps, .queries = queries, .reuse_tail = false, .kv_row_stride = 3 * q_width};
}

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows, int kv_heads) {
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  const int eff_kv_heads = kv_heads > 0 ? kv_heads : heads;
  const std::size_t dense = dense_bytes(path, eff_kv, eff_kv_heads);
  if ((kv_rows > 0 && kv_rows != rows) || eff_kv_heads != heads) return dense;
  if (path != Path::mma_int8 && path != Path::mma_fp8 && path != Path::mma_fp4) return dense;
  const std::size_t rb = (rows >= k_spark_min_sparse_rows && rows <= k_spark_max_rows) ? reblock_bytes(rows, heads) : 0;
  return std::max({dense, spark_bytes(rows, heads), rb});
}

void attend(const Args& args, const Plan& plan, cudaStream_t stream) {
  if (args.rows <= 0 || args.heads <= 0 || args.kv_rows < 0 || args.kv_heads < 0)
    throw std::runtime_error("attend: rows and heads must be positive and kv_rows/kv_heads non-negative");
  const int eff_kv = args.kv_rows > 0 ? args.kv_rows : args.rows;
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  if (args.heads % eff_kv_heads != 0)
    throw std::runtime_error("attend: heads must be divisible by kv_heads");
  const bool is_gqa = eff_kv_heads != args.heads;
  if (plan.rows.active_rows <= 0 || plan.rows.active_rows > args.rows)
    throw std::runtime_error("attend: active_rows " + std::to_string(plan.rows.active_rows) + " outside [1, " +
                             std::to_string(args.rows) + "]");
  if (args.workspace == nullptr || args.out == nullptr)
    throw std::runtime_error("attend: workspace and out must be non-null");
  const bool separate = (args.q != nullptr || args.k != nullptr || args.v != nullptr);
  if (separate) {
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr)
      throw std::runtime_error("attend: separate q, k, v pointers must all be non-null");
  } else if (args.qkv == nullptr) {
    throw std::runtime_error("attend: qkv pointer must be non-null");
  }
  const long long q_width = 1LL * args.heads * head_dim;
  const long long kv_width = 1LL * eff_kv_heads * head_dim;
  if (args.q_row_stride < 0 || args.kv_row_stride < 0)
    throw std::runtime_error("attend: negative row stride");
  if ((args.q_row_stride > 0 && args.q_row_stride < q_width) ||
      (args.kv_row_stride > 0 && args.kv_row_stride < kv_width))
    throw std::runtime_error("attend: row stride smaller than head width");
  if (plan.keys != Keys::all &&
      (separate || eff_kv != args.rows || is_gqa || args.sinks != nullptr || plan.order == nullptr))
    throw std::runtime_error(
        "attend: non-dense plans require packed qkv, kv_rows == rows, kv_heads == heads, sinks == nullptr, and "
        "non-null order");
  if (eff_kv != args.rows && plan.order != nullptr)
    throw std::runtime_error("attend: non-square kv_rows requires plan.order == nullptr");
  if (is_gqa && plan.order != nullptr)
    throw std::runtime_error("attend: GQA requires plan.order == nullptr");
  if (!separate && eff_kv != args.rows)
    throw std::runtime_error("attend: packed qkv requires kv_rows == rows");
  if (!separate && is_gqa)
    throw std::runtime_error("attend: packed qkv requires kv_heads == heads");

  Source src = source(args, plan.rows.active_rows);
  if (plan.rows.reuse == Reuse::load) src.reuse_tail = true;
  switch (plan.keys) {
    case Keys::routed: return attend_routed(args, plan, src, stream);
    case Keys::listed: throw std::runtime_error("attend: listed key tiles are not implemented yet");
    case Keys::all: break;
  }

  Device dev = args.device;
  dev.has_fp8 = dev.has_fp8 && tela::kernels::device_has_fp8();
  dev.has_fp4 = dev.has_fp4 && tela::kernels::device_has_fp4();
  const DenseKernel kernel = pick_dense_kernel(dev, args);

  Path effective_path = args.path;
  switch (kernel) {
    case DenseKernel::none:
      throw std::runtime_error("attend: requested dense attention path is unsupported on this device");
    case DenseKernel::int8_f16:
      effective_path = Path::mma_int8_f16;
      break;
    case DenseKernel::fp8:
    case DenseKernel::fp8_tma_120a:
      effective_path = Path::mma_fp8;
      break;
    case DenseKernel::int8:
      effective_path = Path::mma_int8;
      break;
    case DenseKernel::fp4_120a:
      effective_path = Path::mma_fp4;
      break;
  }

  if (dev.has_fp4 && args.path == Path::mma_fp4 && kernel != DenseKernel::fp4_120a) {
    const char* reason = (args.sinks != nullptr && is_gqa) ? "sinks_and_gqa_require_dense_fp8"
                         : (args.sinks != nullptr)         ? "sinks_require_dense_fp8"
                                                           : "gqa_requires_dense_fp8";
    note_attn_sinks_fp8_fallback(reason);
  }

  const std::size_t need = dense_bytes(effective_path, eff_kv, eff_kv_heads);
  if (args.workspace_bytes < need)
    throw std::runtime_error("attend: workspace smaller than workspace_bytes()");
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * head_dim * sizeof(__nv_bfloat16);
  if (overlaps(args.workspace, need, args.out, out_bytes))
    throw std::runtime_error("attend: dense workspace and out must be disjoint");
  if (args.sinks != nullptr) {
    const std::size_t sinks_bytes = std::size_t(args.heads) * sizeof(float);
    if (overlaps(args.workspace, need, args.sinks, sinks_bytes) ||
        overlaps(args.out, out_bytes, args.sinks, sinks_bytes))
      throw std::runtime_error("attend: dense workspace, out, and sinks must be disjoint");
  }
  if (separate) {
    const std::size_t q_bytes = strided_span_bytes(args.rows, src.row_stride, args.heads);
    const std::size_t kv_bytes = strided_span_bytes(eff_kv, src.kv_row_stride, eff_kv_heads);
    if (overlaps(args.workspace, need, src.q, q_bytes) || overlaps(args.workspace, need, src.k, kv_bytes) ||
        overlaps(args.workspace, need, src.v, kv_bytes) || overlaps(args.out, out_bytes, src.q, q_bytes) ||
        overlaps(args.out, out_bytes, src.k, kv_bytes) || overlaps(args.out, out_bytes, src.v, kv_bytes))
      throw std::runtime_error("attend: dense workspace, q/k/v and out must be disjoint");
  } else {
    const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * head_dim * sizeof(__nv_bfloat16);
    if (overlaps(args.workspace, need, args.qkv, qkv_bytes) || overlaps(args.qkv, qkv_bytes, args.out, out_bytes))
      throw std::runtime_error("attend: dense workspace, qkv and out must be disjoint");
  }
  const bool eff_center_v = args.center_v && (args.sinks == nullptr);
  const DenseOperands ops = carve_dense(effective_path, args.workspace, eff_kv, eff_kv_heads);
  prepare_dense(effective_path, src, plan.order, eff_kv, eff_kv_heads, ops, stream, eff_center_v);
  run_dense_kernel(kernel, src, plan.order, args.rows, args.heads, ops, pick_shape(effective_path, dev), args.out,
                   stream, 0, eff_kv, eff_kv_heads, args.sinks, eff_center_v);
}

}
