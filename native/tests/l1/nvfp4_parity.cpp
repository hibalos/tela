#include "common/gpu_support.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/sha256.h"
#include "gpu/profile.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/h3/dit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::require;

std::array<std::uint8_t, 32> sha256_bytes(const void* data, std::size_t bytes) {
  return Sha256::bytes(data, bytes);
}

using check::EnvGuard;
using check::ScratchDir;

struct StreamGuard {
  cudaStream_t stream = nullptr;
  StreamGuard() { CUDA_CHECK(cudaStreamCreate(&stream)); }
  ~StreamGuard() {
    if (stream) cudaStreamDestroy(stream);
  }
};

std::vector<std::uint8_t> read_device(const void* dev_ptr, std::size_t bytes, cudaStream_t stream) {
  std::vector<std::uint8_t> host(bytes);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return host;
}

std::array<std::uint8_t, 32> hash_block0_qkv_device(const model::Model& m, cudaStream_t stream) {
  const linear::Weight& w = m.weights.blocks[0].qkv;
  const std::size_t code_bytes = std::size_t(w.rows) * (w.cols / 2);
  const std::size_t bs_bytes =
      std::size_t(linear::nvfp4::scale_row_stride(w.rows)) * linear::nvfp4::scale_k64_count(w.cols) * 4;
  const std::size_t sm_bytes = std::size_t(w.cols) * sizeof(__nv_bfloat16);
  const auto codes = read_device(w.codes, code_bytes, stream);
  const auto bs = read_device(w.block_scale, bs_bytes, stream);
  const auto s2 = read_device(w.scale, sizeof(float), stream);
  const auto sm = read_device(w.smooth_scale, sm_bytes, stream);
  Sha256 h;
  h.update(codes.data(), codes.size());
  h.update(bs.data(), bs.size());
  h.update(s2.data(), s2.size());
  h.update(sm.data(), sm.size());
  if (w.rank > 0) {
    const auto lu = read_device(w.lora_up, std::size_t(w.rows) * w.rank * sizeof(__nv_bfloat16), stream);
    const auto ld = read_device(w.lora_down, std::size_t(w.rank) * w.cols * sizeof(__nv_bfloat16), stream);
    h.update(lu.data(), lu.size());
    h.update(ld.data(), ld.size());
  }
  return h.digest();
}

std::vector<fs::path> list_nvfp4_cache_files(const fs::path& nvfp4_dir, std::size_t& tmp_count) {
  tmp_count = 0;
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(nvfp4_dir)) {
    const std::string name = entry.path().filename().string();
    if (name.find(".tmp.") != std::string::npos) ++tmp_count;
    else if (entry.path().extension() == ".safetensors") files.push_back(entry.path());
  }
  return files;
}

}

int main() {
  return test_gpu::run("nvfp4_parity", [] {
    const gpu::Facts facts = gpu::read(0);
    if (!gpu::supported(linear::Format::nvfp4, facts))
      throw check::Skip{"requires Blackwell sm_120/sm_121, got sm_" + std::to_string(facts.cc)};
    const fs::path ckpt = check::checkpoint();
    {
      const Safetensors ckpt_st(ckpt);
      if (model::has_nvfp4_blocks(ckpt_st) || model::has_w4a4_blocks(ckpt_st))
        throw check::Skip{"checkpoint must be an unquantized INT8/BF16 base model: " + ckpt.string()};
    }

    ScratchDir tmp("nvfp4-parity");
    const fs::path cache_root = tmp.dir / "cache";
    const fs::path offline_path = tmp.dir / "offline_nvfp4.safetensors";
    EnvGuard cache_env("TELA_CACHE", cache_root.string());

    model::W4A4LoadOptions opts;
    if (const std::string env_scales = os::env_var("H3_ACT_SCALES"); !env_scales.empty())
      opts.act_scales = fs::path(env_scales);
    opts.nvfp4_hadamard = false;

    const std::vector<lora::Linear> all_linears = model::linears();
    const std::size_t block_linear_count = std::size_t(model::block_count) * 4;
    const lora::Stack empty_stack;
    StreamGuard sg;

    model::export_self_contained_nvfp4(ckpt, empty_stack, offline_path, sg.stream, opts);
    const Safetensors offline_st(offline_path);
    require(model::is_self_contained_nvfp4(offline_st), "offline export must be self-contained NVFP4");

    std::vector<std::string> tensor_names;
    tensor_names.reserve(block_linear_count * 6);
    for (std::size_t i = 0; i < block_linear_count; ++i) {
      const std::string base = "model." + all_linears[i].key;
      tensor_names.push_back(base + ".weight");
      tensor_names.push_back(base + ".weight_scale");
      tensor_names.push_back(base + ".weight_scale_2");
      tensor_names.push_back(base + ".smooth_scale");
      tensor_names.push_back(base + ".lora_up");
      tensor_names.push_back(base + ".lora_down");
    }
    require(tensor_names.size() == 1200, "expected exactly 1200 DiT block NVFP4 v2 tensors");

    std::vector<std::array<std::uint8_t, 32>> offline_hashes;
    offline_hashes.reserve(tensor_names.size());
    for (const std::string& name : tensor_names) {
      const TensorView& v = offline_st.at(name);
      offline_hashes.push_back(sha256_bytes(v.data, v.bytes));
    }

    std::array<std::uint8_t, 32> miss_dev_hash{};
    {
      model::Model m_miss;
      m_miss.profile = gpu::pick(facts, {.weights = linear::Format::nvfp4, .linear = linear::Path::base});
      model::load(m_miss, ckpt, empty_stack, sg.stream, opts);
      miss_dev_hash = hash_block0_qkv_device(m_miss, sg.stream);
    }

    const fs::path nvfp4_dir = cache_root / "nvfp4";
    std::size_t tmp_count = 0;
    const auto cache_files = list_nvfp4_cache_files(nvfp4_dir, tmp_count);
    require(tmp_count == 0, "zero .tmp files may remain after cache-miss calibration");
    require(cache_files.size() == 1, "expected exactly 1 NVFP4 cache file, got " + std::to_string(cache_files.size()));

    const fs::path cache_file = cache_files[0];
    const auto cache_mtime = fs::last_write_time(cache_file);
    {
      const Safetensors cache_st(cache_file);
      require(cache_st.names().size() == 1200,
              "cached NVFP4 v2 file must contain 1200 tensors, got " + std::to_string(cache_st.names().size()));
      require(cache_st.metadata().at("format") == "nvfp4", "cached format metadata mismatch");
      require(cache_st.metadata().at("hadamard") == "none", "cached hadamard metadata mismatch");
      require(cache_st.metadata().at("svd_rank") == "32", "cached svd_rank metadata mismatch");
      require(!cache_st.metadata().at("cache_tag").empty(), "cached cache_tag metadata must be non-empty");
      for (std::size_t i = 0; i < tensor_names.size(); ++i) {
        const TensorView& v = cache_st.at(tensor_names[i]);
        const auto got = sha256_bytes(v.data, v.bytes);
        require(got == offline_hashes[i], "SHA-256 mismatch on tensor " + tensor_names[i]);
      }
    }

    {
      model::Model m_hit;
      m_hit.profile = gpu::pick(facts, {.weights = linear::Format::nvfp4, .linear = linear::Path::base});
      model::load(m_hit, ckpt, empty_stack, sg.stream, opts);
      require(fs::last_write_time(cache_file) == cache_mtime, "dit=nvfp4 cache hit must not rewrite cache file");
      require(hash_block0_qkv_device(m_hit, sg.stream) == miss_dev_hash,
              "dit=nvfp4 cache hit device weights must match cache miss bit-exact");
    }

    {
      model::Model m_a8;
      m_a8.profile = gpu::pick(facts, {.weights = linear::Format::nvfp4, .linear = linear::Path::w4a8});
      model::load(m_a8, ckpt, empty_stack, sg.stream, opts);
      const auto after_files = list_nvfp4_cache_files(nvfp4_dir, tmp_count);
      require(tmp_count == 0 && after_files.size() == 1 && after_files[0] == cache_file,
              "dit=nvfp4a8 must share dit=nvfp4 cache file with zero recalibration");
      require(fs::last_write_time(cache_file) == cache_mtime, "dit=nvfp4a8 shared hit must not rewrite cache file");
      require(hash_block0_qkv_device(m_a8, sg.stream) == miss_dev_hash,
              "dit=nvfp4a8 device weights must match dit=nvfp4 bit-exact");
    }

    std::printf("nvfp4_parity: 1200/1200 tensors SHA-256 identical (offline == miss == hit == nvfp4a8)\n");
  });
}
