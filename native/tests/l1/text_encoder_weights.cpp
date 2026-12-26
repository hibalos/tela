#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>

#include "common/gpu_support.h"
#include "core/check.h"
#include "models/qwen3vl/qwen3vl.h"

namespace {

using namespace tela;
using namespace tela::text_encoder;
using check::require;

struct Fetched {
  const std::byte* device;
  std::byte* host;
  std::size_t bytes;
};

struct Compare {
  const Safetensors& checkpoint;
  Fetched piece;

  void parts(const void* at, std::initializer_list<std::string> names) const {
    const std::byte* p = static_cast<const std::byte*>(at);
    for (const std::string& name : names) {
      const TensorView& tensor = checkpoint.at(name);
      require(p >= piece.device && p + tensor.bytes <= piece.device + piece.bytes, name + ": outside its piece");
      require((p - piece.device) % 256 == 0, name + ": not 256-byte aligned");
      require(std::memcmp(piece.host + (p - piece.device), tensor.data, tensor.bytes) == 0, name + ": bytes differ from the checkpoint");
      p += tensor.bytes;
    }
  }
  void linear(const linear::Weight& w, const std::string& name) const { parts(w.codes, {name + ".weight"}); parts(w.bias, {name + ".bias"}); }
};

void check_layer(const Compare& c, const Layer& l, int layer) {
  const std::string p = "model.layers." + std::to_string(layer) + ".", a = p + "self_attn.", m = p + "mlp.";
  c.parts(l.qkv.codes, {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
  c.parts(l.qkv.scale, {a + "q_proj.weight_scale", a + "k_proj.weight_scale", a + "v_proj.weight_scale"});
  c.parts(l.gate_up.codes, {m + "gate_proj.weight", m + "up_proj.weight"});
  c.parts(l.gate_up.scale, {m + "gate_proj.weight_scale", m + "up_proj.weight_scale"});
  c.parts(l.o.codes, {a + "o_proj.weight"});
  c.parts(l.o.scale, {a + "o_proj.weight_scale"});
  c.parts(l.down.codes, {m + "down_proj.weight"});
  c.parts(l.down.scale, {m + "down_proj.weight_scale"});
  c.parts(l.ln1, {p + "input_layernorm.weight"});
  c.parts(l.ln2, {p + "post_attention_layernorm.weight"});
  c.parts(l.q_norm, {a + "q_norm.weight"});
  c.parts(l.k_norm, {a + "k_norm.weight"});
}

void check_vision(const Compare (&c)[3], const Vision& v, const Config& cfg) {
  c[0].parts(v.patch.codes, {"visual.patch_embed.proj.weight"});
  c[0].parts(v.patch.bias, {"visual.patch_embed.proj.bias"});
  c[0].parts(v.pos, {"visual.pos_embed.weight"});
  for (int b = 0; b < cfg.vision_blocks; ++b) {
    const Compare& s = c[b <= 8 ? 0 : b <= 16 ? 1 : 2];
    const std::string p = "visual.blocks." + std::to_string(b) + ".";
    const VisionBlock& block = v.blocks[b];
    s.linear(block.qkv, p + "attn.qkv");
    s.linear(block.proj, p + "attn.proj");
    s.linear(block.fc1, p + "mlp.linear_fc1");
    s.linear(block.fc2, p + "mlp.linear_fc2");
    s.parts(block.norm1_w, {p + "norm1.weight"});
    s.parts(block.norm1_b, {p + "norm1.bias"});
    s.parts(block.norm2_w, {p + "norm2.weight"});
    s.parts(block.norm2_b, {p + "norm2.bias"});
  }
  const auto merger = [](const Compare& s, const Merger& m, const std::string& p) {
    s.linear(m.fc1, p + "linear_fc1");
    s.linear(m.fc2, p + "linear_fc2");
    s.parts(m.norm_w, {p + "norm.weight"});
    s.parts(m.norm_b, {p + "norm.bias"});
  };
  for (int k = 0; k < 3; ++k) merger(c[k], v.deepstack[k], "visual.deepstack_merger_list." + std::to_string(k) + ".");
  merger(c[2], v.merger, "visual.merger.");
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::size_t resident_bytes() {
  std::ifstream in("/proc/self/status");
  for (std::string line; std::getline(in, line);)
    if (line.rfind("VmRSS:", 0) == 0) return std::stoull(line.substr(6)) * 1024;
  return 0;
}

std::filesystem::path find_checkpoint() {
  if (const std::string env = tela::os::env_var("H3_TEXT_ENCODER"); !env.empty()) return env;
  return check::models_dir() / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
}

}  // namespace

int main(int argc, char** argv) {
  return test_gpu::run("text_encoder_weights", [&] {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    const std::filesystem::path file = find_checkpoint();
    if (!std::filesystem::exists(file)) throw check::Skip{"no text encoder at " + file.string()};
    const Safetensors checkpoint(file);
    const Config cfg = Config::load(checkpoint);

    auto start = std::chrono::steady_clock::now();
    const Host host = load(checkpoint, cfg);
    std::size_t total = 0;
    for (const auto& copies : host.pieces.copies)
      for (const Copy& c : copies) total += c.bytes;
    const std::size_t rss = resident_bytes();
    std::printf("load: %.2f s, pinned %.2f GB for %.2f GB of pieces, resident %.2f GB (%zu B), slot %.1f MB, %zu pieces\n",
                seconds_since(start), (host.region ? host.region->size() : 0) / 1e9, total / 1e9, rss / 1e9, rss,
                host.pieces.slot_bytes / 1e6, host.pieces.copies.size());
    require(int(host.pieces.copies.size()) == vision_pieces + cfg.layers, "53 pieces");

    const Layer shape = layer_at(host.pieces.copies[vision_pieces][0].host, cfg);
    require(shape.qkv.rows == 10240 && shape.gate_up.rows == 51200 && shape.down.cols == 25600, "layer view shapes");

    std::byte* device;
    cudaStream_t stream;
    CUDA_CHECK(cudaMalloc(&device, slots * host.pieces.slot_bytes));
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::byte* back[slots];
    for (std::byte*& b : back) CUDA_CHECK(cudaMallocHost(&b, host.pieces.slot_bytes));

    {
      Ring ring(host.pieces, slots, device, stream);
      const auto fetch = [&](int piece, std::byte* to) {
        const std::byte* slot = ring.acquire(piece);
        std::size_t bytes = 0;
        for (const Copy& c : host.pieces.copies[piece]) bytes = std::max(bytes, c.offset + c.bytes);
        CUDA_CHECK(cudaMemcpyAsync(to, slot, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return Fetched{slot, to, bytes};
      };
      const Fetched v[3] = {fetch(0, back[0]), fetch(1, back[1]), fetch(2, back[2])};
      const Compare c[3] = {{checkpoint, v[0]}, {checkpoint, v[1]}, {checkpoint, v[2]}};
      check_vision(c, vision_at(v[0].device, v[1].device, v[2].device, cfg), cfg);
      for (int piece = 0; piece < vision_pieces; ++piece) ring.release(piece);
      for (int layer = 0; layer < cfg.layers; ++layer) {
        const Fetched f = fetch(vision_pieces + layer, back[0]);
        check_layer({checkpoint, f}, layer_at(f.device, cfg), layer);
        ring.release(vision_pieces + layer);
      }
    }
    std::printf("bytes: all %d pieces equal the checkpoint\n", vision_pieces + cfg.layers);

    const auto plain = [&] {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto t = std::chrono::steady_clock::now();
      for (const auto& copies : host.pieces.copies)
        for (const Copy& c : copies)
          CUDA_CHECK(cudaMemcpyAsync(device + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return seconds_since(t);
    };
    const auto ringed = [&] {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto t = std::chrono::steady_clock::now();
      {
        Ring ring(host.pieces, slots, device, stream);
        for (int piece = 0; piece < vision_pieces + cfg.layers; ++piece) {
          ring.acquire(piece);
          ring.release(piece);
        }
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return seconds_since(t);
    };
    plain();
    std::vector<double> plain_s, ring_s;
    for (int round = 0; round < 3; ++round) {
      plain_s.push_back(plain());
      ring_s.push_back(ringed());
    }
    std::sort(plain_s.begin(), plain_s.end());
    std::sort(ring_s.begin(), ring_s.end());
    const double plain_rate = total / plain_s[1] / 1e9, ring_rate = total / ring_s[1] / 1e9;
    std::printf("rate: ring %.2f GB/s (%.3f s; rounds %.3f %.3f %.3f s), plain pinned copies %.2f GB/s\n", ring_rate, ring_s[1],
                ring_s[0], ring_s[1], ring_s[2], plain_rate);
    if (bench && host.is_pinned())
      require(ring_rate >= 0.9 * plain_rate, "the ring streams below 90 % of plain pinned copies");

    for (std::byte* b : back) CUDA_CHECK(cudaFreeHost(b));
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
