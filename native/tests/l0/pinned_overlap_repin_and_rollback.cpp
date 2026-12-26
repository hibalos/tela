#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using check::EnvGuard;
using check::require;
using namespace tela;
using namespace tela::admission;

constexpr std::size_t KiB = std::size_t(1) << 10;
constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr Resource k_pin{ResourceKind::pin, 0};

std::size_t pin_owned() {
  const auto lim = cuda::memory_ledger().inspect(k_pin);
  require(lim.has_value(), "expected pin resource in ledger");
  return lim->account.owned_bytes;
}

void verify_dma_roundtrip(const Pinned& buf, std::size_t bytes, cudaStream_t stream) {
  Arena dev;
  dev.resize(bytes);
  std::vector<std::byte> back(bytes, std::byte{0});
  CUDA_CHECK(cudaMemcpyAsync(dev.at(0), buf.data(), bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev.at(0), bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(std::memcmp(back.data(), buf.data(), bytes) == 0, "DMA roundtrip mismatch on pinned range");
}

void test_overlap_repin_delta_and_admission_failure() {
  EnvGuard pin_env("TELA_HOST_PIN_LIMIT_MB");
  os::unset_env("TELA_HOST_PIN_LIMIT_MB");
  cuda::refresh_host_memory();
  auto stream = gpu::Stream::create(false, true);

  const std::size_t pin0 = Pinned::total_pinned_bytes();
  require(pin_owned() == pin0, "pin ledger matches total_pinned_bytes at start");

  {
    auto buf = Pinned::reserved(4 * MiB);
    require(buf->pin(0, 64 * KiB, 0, nullptr), "initial pin [0, 64 KiB) must succeed");
    require(buf->is_pinned() && buf->pinned_offset() == 0 && buf->pinned_bytes() == 64 * KiB,
            "initial pin state mismatch");
    require(Pinned::total_pinned_bytes() == pin0 + 64 * KiB, "total_pinned_bytes after initial pin");
    std::memset(buf->data(), 0x5A, 64 * KiB);
    verify_dma_roundtrip(*buf, 64 * KiB, stream);

    require(buf->pin(0, 32 * KiB, 0, nullptr), "overlapping shrink [0, 32 KiB) must succeed");
    require(buf->is_pinned() && buf->pinned_offset() == 0 && buf->pinned_bytes() == 32 * KiB,
            "shrink pin state mismatch");
    require(Pinned::total_pinned_bytes() == pin0 + 32 * KiB, "total_pinned_bytes after shrink");

    require(buf->pin(0, 64 * KiB, 0, nullptr), "overlapping grow [0, 64 KiB) must succeed");
    require(buf->is_pinned() && buf->pinned_offset() == 0 && buf->pinned_bytes() == 64 * KiB,
            "grow pin state mismatch");
    require(Pinned::total_pinned_bytes() == pin0 + 64 * KiB, "total_pinned_bytes after grow");

    os::set_env("TELA_HOST_PIN_LIMIT_MB", "1");
    cuda::refresh_host_memory();

    require(buf->pin(0, 768 * KiB, 0, nullptr), "pin 768 KiB under 1 MiB limit must succeed");
    require(buf->pinned_bytes() == 768 * KiB, "768 KiB pin size mismatch");

    require(buf->pin(0, 1 * MiB, 0, nullptr),
            "overlapping grow 768 KiB -> 1 MiB under 1 MiB limit must succeed via delta check");
    require(buf->is_pinned() && buf->pinned_bytes() == 1 * MiB, "1 MiB grow size mismatch");
    require(Pinned::total_pinned_bytes() == pin0 + 1 * MiB, "total_pinned_bytes after 1 MiB grow");

    require(buf->pin(0, 64 * KiB, 0, nullptr), "shrink back to 64 KiB must succeed");
    require(!buf->pin(0, 2 * MiB, 0, nullptr), "overlapping grow 64 KiB -> 2 MiB past 1 MiB limit must fail");
    require(buf->is_pinned() && buf->pinned_offset() == 0 && buf->pinned_bytes() == 64 * KiB,
            "failed admission re-pin must leave prior [0, 64 KiB) pin intact");
    require(Pinned::total_pinned_bytes() == pin0 + 64 * KiB,
            "failed admission re-pin must leave total_pinned_bytes unchanged");
    verify_dma_roundtrip(*buf, 64 * KiB, stream);

    os::unset_env("TELA_HOST_PIN_LIMIT_MB");
    cuda::refresh_host_memory();
  }

  require(Pinned::total_pinned_bytes() == pin0 && pin_owned() == pin0,
          "Pinned destructor must restore total_pinned_bytes to baseline");
  cuda::memory_ledger().verify();
}

void test_cuda_host_register_failure_rollback() {
  if (!os::env_var("NV_SANITIZER_INJECTION_TRANSPORT_TYPE").empty()) return;
  EnvGuard pin_env("TELA_HOST_PIN_LIMIT_MB");
  os::unset_env("TELA_HOST_PIN_LIMIT_MB");
  cuda::refresh_host_memory();
  auto stream = gpu::Stream::create(false, true);

  const std::size_t pin0 = Pinned::total_pinned_bytes();
  {
    auto buf = Pinned::unpinned(256 * KiB);
    std::memset(buf->data(), 0x3C, 64 * KiB);
    require(buf->pin(0, 64 * KiB, 0, nullptr), "initial [0, 64 KiB) pin must succeed");
    require(Pinned::total_pinned_bytes() == pin0 + 64 * KiB, "pin0 + 64 KiB before conflict");

    CUDA_CHECK(cudaHostRegister(buf->data() + 64 * KiB, 64 * KiB, cudaHostRegisterPortable));
    ScopeGuard unreg_conflict([&] { (void)cudaHostUnregister(buf->data() + 64 * KiB); });

    require(!buf->pin(0, 128 * KiB, 0, nullptr),
            "overlapping re-pin into externally registered [64 KiB, 128 KiB) must fail cudaHostRegister");
    require(buf->is_pinned() && buf->pinned_offset() == 0 && buf->pinned_bytes() == 64 * KiB,
            "rollback after cudaHostRegister failure must restore prior [0, 64 KiB) pin");
    require(Pinned::total_pinned_bytes() == pin0 + 64 * KiB,
            "rollback must preserve exact total_pinned_bytes");
    verify_dma_roundtrip(*buf, 64 * KiB, stream);
  }

  require(Pinned::total_pinned_bytes() == pin0 && pin_owned() == pin0,
          "ledger pin balance must return to baseline after rollback test");
  cuda::memory_ledger().verify();
}

}  // namespace

int main() {
  return test_gpu::run("pinned_overlap_repin_and_rollback", [] {
    test_gpu::VramScope vram;
    test_overlap_repin_delta_and_admission_failure();
    test_cuda_host_register_failure_rollback();
    vram.check_clean("pinned_overlap_repin_and_rollback");
  });
}
