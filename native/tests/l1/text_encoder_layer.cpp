#include "common/gpu_support.h"
#include "common/text_encoder_test.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/ring.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "nn/ctx.h"
#include "text/tokenizer.h"

#include <cstdio>

namespace {

using namespace tela;
using namespace tela::text_encoder;
using test_gpu::DeviceBuf;

void run_case(const char* name, const Config& cfg, const seppia::text::Tokenizer& tok, const Host& host, cudaStream_t stream) {
  const Safetensors dump(check::data(std::string("r3cap/") + name + "/text.safetensors"));
  const Safetensors oracle(check::data(std::string("R3-TE/oracle/") + name + ".safetensors"));
  const auto ids = check::read<std::int32_t>(dump, "lm.input_ids");
  const auto is_vision = check::read<std::uint8_t>(dump, "lm.visual_pos_mask");
  const auto spans = check::read<std::int32_t>(dump, "lm.image_spans");
  const int rows = int(ids.size()), prefix = spans[0] + spans[1] + 1;
  check::require(ids[prefix - 1] == require_token_id(tok, "<|vision_end|>"),
                 std::string(name) + ": the sheet span does not end at a vision_end token");

  Tokens tokens;
  tokens.ids = ids;
  const TensorView& position = dump.at("lm.position_ids");
  for (std::size_t i = 0; i < position.bytes / 8; ++i)
    tokens.positions.push_back(float(reinterpret_cast<const std::int64_t*>(position.data)[i]));
  const std::vector<std::int32_t> segments{0, rows - prefix};
  const DeviceBuf<std::int32_t> d_segments(segments);
  const DeviceBuf<float2> d_rope(rope(tokens, cfg));
  const Rows r{.rows = rows, .prefix_rows = prefix, .cached_rows = prefix, .segments = d_segments.ptr, .clips = 1,
               .rope = d_rope.ptr};
  DeviceBuf<float> d_h(std::size_t(rows) * cfg.hidden);
  DeviceBuf<__nv_bfloat16> d_prefix_kv(std::size_t(2) * cfg.kv_heads * prefix * cfg.head_dim);
  DeviceBuf<std::byte> slot(host.pieces.slot_bytes);

  nn::Ctx mc = nn::Ctx::measure();
  Layer dummy_w{};
  dummy_w.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  dummy_w.o = {.rows = cfg.hidden, .cols = cfg.q_dim()};
  dummy_w.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  dummy_w.down = {.rows = cfg.hidden, .cols = cfg.ffn};
  forward_lm_layer(mc, 0, cfg, dummy_w, r, nullptr, nullptr);
  Arena work_arena;
  work_arena.resize(mc.total_bytes());

  bool is_pass = true;
  for (int layer : {0, 1, 48, 49}) {
    const std::string key = "lm.layer" + std::to_string(layer);
    const auto in_fp32 = check::read<float>(dump, key + ".in");
    d_h.upload(in_fp32);
    const Pieces one{{host.pieces.copies[vision_pieces + layer]}, host.pieces.slot_bytes};
    Ring ring(one, 1, slot.ptr, stream);
    nn::Ctx ctx = nn::Ctx::over(work_arena.at(0), work_arena.capacity(), stream);
    forward_lm_layer(ctx, 0, cfg, layer_at(ring.acquire(0), cfg), r, d_h.ptr, d_prefix_kv.ptr);
    ring.release(0);
    std::vector<float> got(std::size_t(rows) * cfg.hidden);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_h.ptr, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto want = check::read<float>(oracle, "layer" + std::to_string(layer) + ".oracle");
    const auto ours = te_test::rel_l2(got, want, is_vision, cfg.hidden);
    const auto vs_ref = te_test::rel_l2(got, check::read<float>(dump, key + ".out"), is_vision, cfg.hidden);
    const double ref_err = te_test::bar(name, "layer" + std::to_string(layer), "all");
    const double limit = ref_err + 1.5e-4;
    const bool ok = ours.all <= limit;
    std::printf("%s layer %d: ours to oracle %.3e (vision %.3e, text %.3e) | ref %.3e (bar %.3e, ratio %.3f) | ours to ref %.3e  %s\n",
                name, layer, ours.all, ours.vision, ours.text, ref_err, limit, ours.all / ref_err, vs_ref.all, ok ? "pass" : "FAIL");
    is_pass = is_pass && ok;
  }
  check::require(is_pass, std::string(name) + ": a layer is farther from the FP32 oracle than the reference + spread");
}

}  // namespace

int main() {
  return test_gpu::run("text_encoder_layer", [] {
    const Safetensors file(te_test::checkpoint());
    const Config cfg = Config::load(file);
    const seppia::text::Tokenizer tok = load_tokenizer_dir(check::repo("native/assets/qwen2-tokenizer"));
    const Host host = load(file, cfg);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const char* name : te_test::cases) run_case(name, cfg, tok, host, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
