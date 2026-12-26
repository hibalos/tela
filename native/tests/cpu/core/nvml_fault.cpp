#include "common/test_support.h"
#include "core/os/nvml.h"
#include "core/perf.h"

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {

using check::require;
namespace os = tela::os;

constexpr std::size_t MiB = std::size_t(1) << 20;

struct MockState {
  os::NvmlReturn init_rc = os::k_nvml_success;
  os::NvmlReturn pci_rc = os::k_nvml_success;
  os::NvmlReturn uuid_rc = os::k_nvml_success;
  os::NvmlReturn idx_rc = os::k_nvml_success;
  os::NvmlReturn compute_rc = os::k_nvml_success;
  os::NvmlReturn graphics_rc = os::k_nvml_success;
  os::NvmlReturn mem_rc = os::k_nvml_success;
  std::vector<os::NvmlProcessInfo> compute_list;
  std::vector<os::NvmlProcessInfo> graphics_list;
  std::atomic<int> pci_calls{0};
  std::atomic<int> uuid_calls{0};
  std::atomic<int> idx_calls{0};
  std::atomic<int> mem_calls{0};
  std::atomic<int> compute_calls{0};
  std::atomic<int> graphics_calls{0};
  std::atomic<bool> fail_graphics_tdr{false};
  std::atomic<bool> infinite_insufficient{false};
  std::atomic<unsigned int> bogus_count{0};
};

MockState* g_mock = nullptr;

os::NvmlReturn mock_init() { return g_mock->init_rc; }

os::NvmlReturn mock_device_by_pci(const char*, os::NvmlDevice* out) {
  g_mock->pci_calls.fetch_add(1, std::memory_order_relaxed);
  if (g_mock->pci_rc != os::k_nvml_success) return g_mock->pci_rc;
  *out = reinterpret_cast<os::NvmlDevice>(0x1001);
  return os::k_nvml_success;
}

os::NvmlReturn mock_device_by_uuid(const char*, os::NvmlDevice* out) {
  g_mock->uuid_calls.fetch_add(1, std::memory_order_relaxed);
  if (g_mock->uuid_rc != os::k_nvml_success) return g_mock->uuid_rc;
  *out = reinterpret_cast<os::NvmlDevice>(0x2002);
  return os::k_nvml_success;
}

os::NvmlReturn mock_device_by_index(unsigned int, os::NvmlDevice* out) {
  g_mock->idx_calls.fetch_add(1, std::memory_order_relaxed);
  if (g_mock->idx_rc != os::k_nvml_success) return g_mock->idx_rc;
  *out = reinterpret_cast<os::NvmlDevice>(0x3003);
  return os::k_nvml_success;
}

os::NvmlReturn mock_memory_info(os::NvmlDevice, os::NvmlMemory* out) {
  g_mock->mem_calls.fetch_add(1, std::memory_order_relaxed);
  if (g_mock->mem_rc != os::k_nvml_success) return g_mock->mem_rc;
  out->total = 24ULL << 30;
  out->free = 20ULL << 30;
  out->used = 4ULL << 30;
  return os::k_nvml_success;
}

os::NvmlReturn serve_list(const std::vector<os::NvmlProcessInfo>& list, os::NvmlReturn rc, unsigned int* count,
                          os::NvmlProcessInfo* out) {
  if (g_mock->infinite_insufficient.load(std::memory_order_acquire)) {
    const unsigned int bogus = g_mock->bogus_count.load(std::memory_order_acquire);
    *count = bogus > 0 ? bogus : (*count + 4u);
    return os::k_nvml_err_insufficient_size;
  }
  if (rc != os::k_nvml_success) return rc;
  const auto n = static_cast<unsigned int>(list.size());
  if (*count < n) {
    *count = n;
    return os::k_nvml_err_insufficient_size;
  }
  for (unsigned int i = 0; i < n; ++i) out[i] = list[i];
  *count = n;
  return os::k_nvml_success;
}

os::NvmlReturn mock_compute(os::NvmlDevice, unsigned int* count, os::NvmlProcessInfo* out) {
  g_mock->compute_calls.fetch_add(1, std::memory_order_relaxed);
  return serve_list(g_mock->compute_list, g_mock->compute_rc, count, out);
}

os::NvmlReturn mock_graphics(os::NvmlDevice, unsigned int* count, os::NvmlProcessInfo* out) {
  g_mock->graphics_calls.fetch_add(1, std::memory_order_relaxed);
  if (g_mock->fail_graphics_tdr.load(std::memory_order_acquire)) return os::k_nvml_err_gpu_is_lost;
  return serve_list(g_mock->graphics_list, g_mock->graphics_rc, count, out);
}

os::NvmlOps make_ops() {
  return {
      .init = &mock_init,
      .device_by_index = &mock_device_by_index,
      .device_by_uuid = &mock_device_by_uuid,
      .device_by_pci = &mock_device_by_pci,
      .memory_info = &mock_memory_info,
      .compute_running_processes = &mock_compute,
      .graphics_running_processes = &mock_graphics,
  };
}

void test_process_usage_compute_graphics_and_soft_errors() {
  MockState st;
  g_mock = &st;
  os::NvmlClient client(make_ops(), false);
  require(client.is_ready() && !client.is_faulted(), "mock client initializes cleanly");
  os::NvmlDevice dev = client.lookup_device("0000:01:00.0", "GPU-0000", 0);
  require(dev == reinterpret_cast<os::NvmlDevice>(0x1001), "lookup_device prefers PCI handle");

  st.compute_list.clear();
  st.graphics_list = {{100, 128 * MiB, 0, 0}, {42, 512 * MiB, 0, 0}};
  const auto gfx_only = client.process_usage_bytes(dev, 42);
  require(gfx_only.has_value() && *gfx_only == 512 * MiB, "graphics-only WDDM process returns 512 MiB");

  st.compute_list = {{42, 256 * MiB, 0, 0}, {99, 1024 * MiB, 0, 0}};
  const auto both = client.process_usage_bytes(dev, 42);
  require(both.has_value() && *both == 512 * MiB, "compute + graphics returns max(256, 512) = 512 MiB");

  st.compute_list = {{42, std::numeric_limits<unsigned long long>::max(), 0, 0}};
  st.graphics_list = {{42, std::numeric_limits<unsigned long long>::max(), 0, 0}};
  require(!client.process_usage_bytes(dev, 42).has_value(), "NVML ~0ULL sentinel returns nullopt");

  constexpr os::NvmlReturn k_soft_errors[] = {
      os::k_nvml_err_uninitialized,
      os::k_nvml_err_invalid_argument,
      os::k_nvml_err_not_supported,
      os::k_nvml_err_no_permission,
      os::k_nvml_err_not_found,
      os::k_nvml_err_driver_not_loaded,
      os::k_nvml_err_unknown,
  };
  for (os::NvmlReturn rc : k_soft_errors) {
    st.compute_rc = rc;
    st.graphics_rc = rc;
    require(!client.process_usage_bytes(dev, 42).has_value(), "soft NVML error returns nullopt without throwing");
    require(!client.is_faulted(), "soft NVML error never trips TDR fault latch");
  }

  st.compute_rc = os::k_nvml_success;
  st.graphics_rc = os::k_nvml_success;
  st.infinite_insufficient.store(true, std::memory_order_release);
  st.compute_calls.store(0, std::memory_order_relaxed);
  st.graphics_calls.store(0, std::memory_order_relaxed);
  require(!client.process_usage_bytes(dev, 42).has_value(), "bounded insufficient_size loop exits cleanly");
  require(st.compute_calls.load() == 8 && st.graphics_calls.load() == 8,
          "insufficient_size retry bounded to 8 attempts per list");

  st.bogus_count.store(100000u, std::memory_order_release);
  st.compute_calls.store(0, std::memory_order_relaxed);
  require(!client.process_usage_bytes(dev, 42).has_value(), "count > 65536 rejected immediately without OOM");
  require(st.compute_calls.load() == 1, "oversized count aborts on first attempt");

  st.infinite_insufficient.store(false, std::memory_order_release);
  st.bogus_count.store(0, std::memory_order_release);
  os::NvmlOps graphics_only_ops = make_ops();
  graphics_only_ops.compute_running_processes = nullptr;
  st.graphics_list = {{77, 320 * MiB, 0, 0}};
  os::NvmlClient gfx_client(graphics_only_ops, false);
  const auto g77 = gfx_client.process_usage_bytes(dev, 77);
  require(g77.has_value() && *g77 == 320 * MiB, "missing compute op still queries graphics op");
}

void test_lookup_device_fallback_chain() {
  MockState st;
  g_mock = &st;
  os::NvmlClient client(make_ops(), true);

  st.pci_rc = os::k_nvml_err_not_found;
  st.uuid_rc = os::k_nvml_success;
  require(client.lookup_device("0000:01:00.0", "GPU-1234", 0) == reinterpret_cast<os::NvmlDevice>(0x2002),
          "lookup_device falls back from PCI to UUID");

  st.uuid_rc = os::k_nvml_err_not_supported;
  st.idx_rc = os::k_nvml_success;
  require(client.lookup_device("0000:01:00.0", "GPU-1234", 0) == reinterpret_cast<os::NvmlDevice>(0x3003),
          "lookup_device falls back from UUID to index");

  {
    tela::perf::RunScope scope;
    st.idx_rc = os::k_nvml_err_driver_not_loaded;
    require(client.lookup_device("0000:01:00.0", "GPU-1234", 0) == nullptr,
            "lookup_device returns nullptr when all fallbacks fail");
    require(!client.is_faulted(), "soft lookup failure never trips TDR fault latch");
    require(tela::perf::state().snapshot().note_count("nvml_unavailable") == 1,
            "unavailable lookup emits one-shot nvml_unavailable perf note");
    require(client.lookup_device("0000:01:00.0", "GPU-1234", 0) == nullptr, "repeat failure returns nullptr");
    require(tela::perf::state().snapshot().note_count("nvml_unavailable") == 1,
            "nvml_unavailable note is latched once");
  }

  MockState tdr_st;
  tdr_st.pci_rc = os::k_nvml_err_gpu_is_lost;
  g_mock = &tdr_st;
  os::NvmlClient tdr_client(make_ops(), false);
  require(tdr_client.lookup_device("0000:01:00.0", "GPU-1234", 0) == nullptr && tdr_client.is_faulted(),
          "TDR fault on PCI lookup latches fault immediately");
  require(tdr_st.uuid_calls.load() == 0 && tdr_st.idx_calls.load() == 0,
          "TDR fault short-circuits UUID and index fallbacks");
}

void test_tdr_fault_latch_and_concurrency() {
  {
    MockState st;
    st.init_rc = os::k_nvml_err_reset_required;
    g_mock = &st;
    os::NvmlClient bad_init(make_ops(), false);
    require(!bad_init.is_ready() && bad_init.is_faulted() && bad_init.last_fault_status() == os::k_nvml_err_reset_required,
            "TDR error in init latches faulted state");
  }

  MockState st;
  st.compute_list = {{42, 64 * MiB, 0, 0}};
  st.graphics_list = {{42, 128 * MiB, 0, 0}};
  g_mock = &st;
  os::NvmlClient client(make_ops(), false);
  os::NvmlDevice dev = reinterpret_cast<os::NvmlDevice>(0x1001);

  constexpr int k_threads = 8;
  std::barrier start(k_threads);
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      start.arrive_and_wait();
      for (int iter = 0; iter < 64; ++iter) {
        if (t == 0 && iter == 16) st.fail_graphics_tdr.store(true, std::memory_order_release);
        os::NvmlMemory mem{};
        (void)client.memory_info(dev, &mem);
        (void)client.process_usage_bytes(dev, 42);
      }
    });
  }
  for (std::thread& w : workers) w.join();

  require(client.is_faulted() && !client.is_ready(), "TDR fault in graphics query trips fault latch under concurrency");
  require(client.last_fault_status() == os::k_nvml_err_gpu_is_lost, "fault status records GPU_IS_LOST");
  const int calls_before = st.mem_calls.load(std::memory_order_relaxed);
  os::NvmlMemory mem{};
  require(client.memory_info(dev, &mem) == os::k_nvml_err_gpu_is_lost, "faulted client returns GPU_IS_LOST");
  require(st.mem_calls.load(std::memory_order_relaxed) == calls_before, "faulted client never re-invokes NVML op");
  require(!client.process_usage_bytes(dev, 42).has_value(), "faulted client process_usage_bytes returns nullopt");
}

}  // namespace

int main() {
  return check::run("nvml_fault", [] {
    test_process_usage_compute_graphics_and_soft_errors();
    test_lookup_device_fallback_chain();
    test_tdr_fault_latch_and_concurrency();
  });
}
