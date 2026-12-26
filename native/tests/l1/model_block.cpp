#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/h3/dit.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;

constexpr int tested_blocks[] = {0, 49};
struct Reference {
  const char* name;
  const char* dump;
  std::vector<int> steps;
  bool is_bar;
};
const Reference references[] = {{"sage", "S1-01/h5-dumps/crush05-dump/dump", {0, 1, 2, 5}, true},
                                {"sdpa", "S1-01/h6-spread/B-sdpa/dump", {0}, false}};

template <class T>
std::vector<T> reorder(const layout::Layout& layout, const std::vector<T>& rows, bool is_to_engine) {
  const std::size_t width = rows.size() / layout.rows;
  std::vector<T> out(rows.size());
  for (int r = 0; r < layout.rows; ++r) {
    const std::size_t comfy = std::size_t(r) * width, engine = std::size_t(layout.engine_row[r]) * width;
    std::memcpy(&out[is_to_engine ? engine : comfy], &rows[is_to_engine ? comfy : engine], width * sizeof(T));
  }
  return out;
}

template <class T>
void upload(T* device, const std::vector<T>& host) {
  CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T>
T* put(Heap& heap, const std::vector<T>& host) {
  T* device = static_cast<T*>(heap.alloc(host.size() * sizeof(T)));
  upload(device, host);
  return device;
}

void put_block(Heap& heap, const Safetensors& merged, const Safetensors& checkpoint, int index, model::Block& block) {
  const std::string name = "blocks." + std::to_string(index) + ".", stored = "model.diffusion_model." + name;
  auto weight = [&](const std::string& linear) {
    const std::string key = "pika_1+slider_1.5/" + name + linear;
    const TensorView& codes = merged.at(key + ".weight");
    return linear::Weight{.codes = put(heap, check::read<std::int8_t>(merged, key + ".weight")),
                          .scale = put(heap, check::read<float>(merged, key + ".weight_scale")),
                          .rows = int(codes.shape[0]), .cols = int(codes.shape[1])};
  };
  block.qkv = weight("attn.qkv_proj"), block.out = weight("attn.out_proj");
  block.fc1 = weight("mlp.fc1"), block.fc2 = weight("mlp.fc2");
  block.norm1 = put(heap, check::read<__nv_bfloat16>(checkpoint, stored + "norm1.weight"));
  block.norm2 = put(heap, check::read<__nv_bfloat16>(checkpoint, stored + "norm2.weight"));
  block.q_norm = put(heap, check::read<__nv_bfloat16>(checkpoint, stored + "attn.q_norm.weight"));
  block.k_norm = put(heap, check::read<__nv_bfloat16>(checkpoint, stored + "attn.k_norm.weight"));
  block.adaln = put(heap, check::read<__nv_bfloat16>(checkpoint, stored + "adaln_proj.linear.weight"));
  std::vector<float> bias;
  for (__half value : check::read<__half>(checkpoint, stored + "adaln_proj.linear.bias"))
    bias.push_back(__bfloat162float(__float2bfloat16(__half2float(value))));  // the reference's BF16 rounding
  block.adaln_bias = put(heap, bias);
}

}  // namespace

int main() {
  return test_gpu::run("model_block", [] {
    const std::filesystem::path tables_dump = check::data(references[0].dump);
    const model::Request request = engine::request::read(check::data("p01/crush-05mp/request.safetensors"));
    const Safetensors merged(check::data("p01/crush-05mp/weights.safetensors")), checkpoint(check::checkpoint());

    model::Model model;
    model.profile = gpu::pick(gpu::read(0), {});
    if (model.profile.precision.weights != linear::Format::int8) throw check::Skip{"the dumped block weights are INT8"};
    const plan::Settings attention{.variant = plan::Variant::spark};  // the default render: steps 1-2 dense, 3-6 Spark
    const layout::Layout& layout = request.layout;
    const int steps = int(request.sigmas.size()) - 1;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    model.plan = plan::open(attention);
    model::prepare(model, request, attention, 0);
    const model::Buffers& b = model.buffers;
    plan::begin(attention, layout.plan, model::k_plan_dims, model.plan, b.plan_state, stream);

    std::string over;
    for (int block : tested_blocks) {
      put_block(model.heap, merged, checkpoint, block, model.weights.blocks[block]);
      for (const Reference& reference : references) {
        const std::filesystem::path dumps = check::data(reference.dump);
        for (int step : reference.steps) {
          const std::filesystem::path at = dumps / ("step" + std::to_string(step));
          const Safetensors dump(at / ("block" + std::to_string(block) + ".safetensors"));
          const Safetensors tables(tables_dump / ("step" + std::to_string(step)) / "step.safetensors");
          const model::Modulation mod = model::assign_modulation(request, request.sigmas[step]);
          const std::vector<float> curve = check::read<float>(tables, "t_emb");
          check::require(curve.size() == mod.timesteps.size() * model::curve_dim, "the dump's timesteps differ from ours");
          upload(b.curve + std::size_t(step) * b.timesteps * model::curve_dim, curve);
          upload(b.ranges + std::size_t(step) * b.range_count, mod.ranges);
          upload(b.rope, reorder(layout, check::read<__nv_bfloat16>(tables, "rope_freqs"), true));
          upload(b.h, reorder(layout, check::read<__nv_bfloat16>(dump, "x_in"), true));

          model::run_block(model, {.step = step, .steps = steps, .block = block, .blocks = model::block_count, .layout = &layout.plan},
                           mod, attention, b.h, stream, &layout);
          std::vector<__nv_bfloat16> out(std::size_t(layout.rows) * model::hidden);
          CUDA_CHECK(cudaMemcpyAsync(out.data(), b.h, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const std::string name = std::string(reference.name) + "-step" + std::to_string(step) + "-block" + std::to_string(block);
          const Safetensors oracle_file(check::data("S2-01/oracle/" + name + ".safetensors"));
          const std::vector<float> oracle = check::read<float>(oracle_file, "x_out");
          const std::vector<__nv_bfloat16> ours = reorder(layout, out, false), theirs = check::read<__nv_bfloat16>(dump, "x_out");
          const double error = check::rel_l2(ours, oracle), bar = check::rel_l2(theirs, oracle);
          std::printf("block %2d  step %d  %s input  vs oracle: ours %.5f  %s %.5f   ours vs %s %.5f\n", block, step + 1,
                      reference.name, error, reference.name, bar, reference.name, check::rel_l2(ours, theirs));
          if (reference.is_bar && error > bar) over += std::string(over.empty() ? "" : ", ") + name;
        }
      }
    }
    plan::close(model.plan);
    CUDA_CHECK(cudaStreamDestroy(stream));
    check::require(over.empty(), "over the bar: " + over);
  });
}
