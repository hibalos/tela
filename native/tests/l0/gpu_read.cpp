#include "common/test_support.h"
#include "core/check.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "kernels/common/l2.h"
#include "common/gpu_support.h"

#include <cstdio>
#include <iostream>
#include <string>

using namespace tela;

int main() {
  return test_gpu::run("gpu_read", [] {
    const gpu::Facts facts = gpu::read(0);

    std::string line;
#ifdef _WIN32
    FILE* pipe = _popen("nvidia-smi -i 0 --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits", "r");
#else
    FILE* pipe = popen("nvidia-smi -i 0 --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits", "r");
#endif
    if (!pipe) throw check::Skip{"cannot run nvidia-smi"};
    for (int c; (c = std::fgetc(pipe)) != EOF && c != '\n';) line += static_cast<char>(c);
#ifdef _WIN32
    _pclose(pipe);
#else
    pclose(pipe);
#endif

    int major = 0, minor = 0, integrated = 0;
    unsigned long long mib = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
    const int fields = std::sscanf(line.c_str(), "%d.%d, %llu", &major, &minor, &mib);
    if (fields != 2 || !integrated) check::require(fields == 3, "cannot parse nvidia-smi output: " + line);
    const unsigned long long total = fields == 2 ? os::host_mem_info().total_bytes : mib << 20;

    const gpu::Profile profile = gpu::pick(facts, {});
    std::cerr << "read cc=" << facts.cc << " sms=" << facts.sms << " l2=" << facts.l2 << " smem_per_sm=" << facts.smem_per_sm
              << " smem=" << facts.smem << " vram=" << facts.vram << " has_fp8=" << facts.has_fp8
              << " precision=" << gpu::name(profile.precision) << "  nvidia-smi: " << line << "\n";

    check::require(facts.cc == major * 10 + minor, "cc matches compute_cap");
    check::require(facts.has_fp8 == (facts.cc >= 89), "has_fp8 is cc >= 8.9");
    check::require(facts.has_fp4 == (facts.cc >= 120), "has_fp4 is cc >= 12.0");
    check::require(facts.vram <= total && facts.vram > total / 100 * 95, "vram matches memory.total within the driver reserve");
    check::require(facts.sms > 0 && facts.l2 > 0 && facts.smem_per_sm > 0 && facts.smem > 0, "every size is filled");
    check::require(!check::error_of([] { (void)gpu::read(-1); }).empty(), "gpu::read(-1) must throw");
    check::require(!check::error_of([] { (void)gpu::read(999); }).empty(), "gpu::read(999) must throw");
    (void)cudaGetLastError();

    CUDA_CHECK(cudaSetDevice(0));
    const l2::KernelProbe kp0 = l2::probe_kernel_image(0);
    check::require(kp0.ok && kp0.error_code == 0 && !kp0.missing_image && !l2::compiled_cuda_architectures().empty(),
                   "l2::probe_kernel_image(0) succeeds and compiled_cuda_architectures is non-empty");
    check::require(cudaGetLastError() == cudaSuccess, "l2::probe_kernel_image(0) leaves no sticky CUDA error");
    for (int bad_dev : {-1, 999}) {
      const l2::KernelProbe kp_bad = l2::probe_kernel_image(bad_dev);
      check::require(!kp_bad.ok && kp_bad.error_code != 0 && kp_bad.error_name != nullptr && !kp_bad.missing_image,
                     "l2::probe_kernel_image(" + std::to_string(bad_dev) + ") fails cleanly without missing_image");
      int cur_dev = -1;
      CUDA_CHECK(cudaGetDevice(&cur_dev));
      check::require(cur_dev == 0, "l2::probe_kernel_image preserves caller device");
      check::require(cudaGetLastError() == cudaSuccess, "l2::probe_kernel_image clears sticky CUDA error");
    }
  });
}
