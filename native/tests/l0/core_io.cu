#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "common/gpu_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;

namespace {

using EnvRestore = check::EnvGuard;

fs::path io_scratch_dir() {
#ifndef _WIN32
  std::error_code ec;
  if (fs::is_directory("/var/tmp", ec)) return "/var/tmp";
#endif
  return fs::temp_directory_path();
}

void evict_cache(const fs::path& path) {
#if defined(__linux__)
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

struct SliceSpec {
  std::size_t off;
  std::size_t len;
};

void run_parity_case(const fs::path& path, const std::vector<std::uint8_t>& ref, bool warm) {
  if (!warm) evict_cache(path);
  os::MappedFile mf(path);
  if (warm) {
    volatile std::uint8_t acc = 0;
    for (std::size_t i = 0; i < mf.size(); i += 4096)
      acc = static_cast<std::uint8_t>(acc ^ static_cast<std::uint8_t>(mf.data()[i]));
    (void)acc;
#if defined(__linux__)
    require(mf.is_cached(0, mf.size()) && mf.prefers_cached_read(), "warm Linux path must exercise read_cached()");
#endif
  } else {
#if defined(__linux__)
    if (mf.direct_align_bytes() > 0)
      require(!mf.is_cached(0, mf.size()), "cold Linux path must stay uncached for O_DIRECT");
#endif
  }

  const std::size_t fsz = ref.size();
  const std::vector<SliceSpec> specs = {
      {fsz - 317, 317},
      {fsz - 1, 1},
      {2 * 1024 * 1024 + 13, std::size_t(70) << 20},
      {0, 1},
      {17, 4095},
      {4096, 4096},
      {4096 + 2048, 4096},
      {12289, 4097},
      {40960, 128 * 1024},
      {40960 + 128 * 1024 + (std::size_t(64) << 10), 8192},
      {40960 + 128 * 1024 + (std::size_t(64) << 10) + 8192 + (std::size_t(64) << 10) + 1, 8192},
      {512 * 1024, (std::size_t(1) << 20) + 19},
  };

  std::size_t total_bytes = 0;
  for (const SliceSpec& s : specs) total_bytes += s.len;

  tela::PinnedUploader host_loader("test_core_io_host");
  std::vector<std::byte> host_out(total_bytes, std::byte{0xdd});
  std::vector<tela::HostCopy> host_batch;
  std::size_t dst_off = 0;
  for (const SliceSpec& s : specs) {
    host_batch.push_back({host_out.data() + dst_off, {mf.data() + s.off, s.len, &mf, s.off}});
    dst_off += s.len;
  }
  host_loader.read_host_batch(host_batch);
  require(!host_loader.ready(), "read_host_batch must not initialize CUDA ring");

  dst_off = 0;
  for (const SliceSpec& s : specs) {
    require(std::memcmp(host_out.data() + dst_off, ref.data() + s.off, s.len) == 0,
            std::string("read_host_batch mismatch warm=") + (warm ? "1" : "0") + " off=" + std::to_string(s.off) +
                " len=" + std::to_string(s.len));
    dst_off += s.len;
  }

  constexpr std::size_t k_bypass_bytes = std::size_t(17) << 20;
  void* aligned_dst = os::alloc_host(k_bypass_bytes);
  std::memset(aligned_dst, 0xee, k_bypass_bytes);
  if (!warm) evict_cache(path);
  host_loader.read_host(aligned_dst, {mf.data() + 4096, k_bypass_bytes, &mf, 4096});
  require(std::memcmp(aligned_dst, ref.data() + 4096, k_bypass_bytes) == 0, "aligned direct bypass parity");
  os::free_host(aligned_dst, k_bypass_bytes);

  if (!warm) evict_cache(path);
  tela::Arena dev_buf;
  dev_buf.resize(total_bytes);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  tela::PinnedUploader dev_loader("test_core_io_dev");
  std::vector<tela::DevCopy> dev_batch;
  dst_off = 0;
  for (const SliceSpec& s : specs) {
    dev_batch.push_back({dev_buf.at(dst_off), {mf.data() + s.off, s.len, &mf, s.off}});
    dst_off += s.len;
  }
  const auto span = specs[2];
  dev_loader.upload_streamed(dev_buf.at(0), {mf.data() + span.off, 0, span.len, &mf}, stream.get());
  std::vector<std::byte> streamed(span.len);
  CUDA_CHECK(cudaMemcpyAsync(streamed.data(), dev_buf.at(0), span.len, cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(streamed.data(), ref.data() + span.off, span.len) == 0, "streamed file upload mismatch");
  dev_loader.upload_batch(dev_batch, stream.get());
  dev_loader.drain();

  std::vector<std::byte> back(total_bytes, std::byte{0xaa});
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), total_bytes, cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));

  dst_off = 0;
  for (const SliceSpec& s : specs) {
    require(std::memcmp(back.data() + dst_off, ref.data() + s.off, s.len) == 0,
            std::string("upload_batch mismatch warm=") + (warm ? "1" : "0") + " off=" + std::to_string(s.off) +
                " len=" + std::to_string(s.len));
    dst_off += s.len;
  }
}

void run_edge_cases(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  evict_cache(path);
  os::MappedFile mf(path);

  tela::PinnedUploader loader("test_core_io_edge");
  std::vector<std::byte> bad_dst(std::size_t(1) << 20);
  if (mf.direct_align_bytes() > 0) {
    const std::string err = check::error_of([&] {
      loader.read_host(bad_dst.data(), {nullptr, std::size_t(1) << 20, &mf, mf.size() + 4096});
    });
    require(!err.empty(), "out-of-range direct read must propagate exception without deadlock");
  }
  std::vector<std::byte> good_dst(8192);
  loader.read_host(good_dst.data(), {mf.data() + 4096, good_dst.size(), &mf, 4096});
  require(std::memcmp(good_dst.data(), ref.data() + 4096, good_dst.size()) == 0,
          "uploader remains usable after worker exception");

  EnvRestore guard("TELA_RAM_BUDGET");
  os::set_env("TELA_RAM_BUDGET", "1mb");
  tela::PinnedUploader low_ram_loader("test_core_io_lowram");
  tela::Arena dev_buf;
  dev_buf.resize(std::size_t(1) << 20);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const tela::DevCopy copy{dev_buf.at(0), {mf.data() + 123, std::size_t(1) << 20, &mf, 123}};
  low_ram_loader.upload_batch(std::span<const tela::DevCopy>(&copy, 1), stream.get());
  require(!low_ram_loader.ready(), "low host RAM must fall back to ready() == false");
  std::vector<std::byte> back(std::size_t(1) << 20);
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), back.size(), cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(back.data(), ref.data() + 123, back.size()) == 0, "ready() == false fallback bit-exact");
  low_ram_loader.upload_streamed(dev_buf.at(0), {mf.data() + 157, 0, copy.src.bytes, &mf}, stream.get());
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), back.size(), cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(back.data(), ref.data() + 157, back.size()) == 0, "pageable streamed fallback mismatch");
}

#ifdef _WIN32
void run_partial_upload_retry(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  constexpr std::size_t off = 137, chunk = tela::PinnedUploader::k_default_slot_bytes;
  const std::size_t len = ref.size() - off;
  require(len > chunk, "fixture must cross a staging slot");
  auto file = std::make_shared<os::MappedFile>(path);
  auto stream = tela::gpu::Stream::create();
  tela::Heap heap;
  void* restored = heap.alloc_unmapped(len, 256, file, off);
  auto* up = heap.stream_uploader();
  const tela::Pieces pieces{{heap.host_copies(0, len)}, len};
  tela::Arena dev;
  dev.resize(len);
  const auto baseline = tela::Pinned::total_pinned_bytes();
  EnvRestore limit("TELA_HOST_PIN_LIMIT_MB");
  os::set_env("TELA_HOST_PIN_LIMIT_MB", "256");
  auto prime = [&] { up->upload_streamed(dev.at(0), {file->data() + off, 0, 1, file.get()}, stream.get()); };
  prime();
  if (!up->ready()) throw check::Skip{"two pinned staging slots unavailable"};
  const auto pins = tela::Pinned::total_pinned_bytes();
  require(pins - baseline == 2 * (chunk + 2 * tela::PinnedUploader::k_direct_align_bytes), "two pinned slots required");
  constexpr std::uint8_t sentinel = 0xd3;
  CUDA_CHECK(cudaMemsetAsync(dev.at(0), sentinel, len, stream.get()));
  std::vector<std::uint8_t> back(len);
  auto download = [&](const void* src) {
    CUDA_CHECK(cudaMemcpyAsync(back.data(), src, len, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  };

  auto lease_and_read = [&] {
    tela::Ring ring(pieces, 1, static_cast<std::byte*>(dev.at(0)), stream.get(), up);
    auto lease = ring.lease(0);
    download(lease.ptr);
  };

  HANDLE raw = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  require(raw != INVALID_HANDLE_VALUE, "open second-chunk lock handle");
  std::unique_ptr<void, decltype(&CloseHandle)> handle(raw, CloseHandle);
  OVERLAPPED lock{};
  lock.Offset = static_cast<DWORD>(off + chunk);
  require(LockFileEx(raw, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &lock),
          "lock second chunk of streamed span");
  const auto ring_error = check::error_of(lease_and_read);
  require(ring_error.find("ReadFile cached") != std::string::npos, "lease must propagate the original read failure");
  download(dev.at(0));
  require(std::memcmp(back.data(), ref.data() + off, chunk) == 0, "first DMA missing on failed lease");
  require(std::all_of(back.begin() + chunk, back.end(), [](auto b) { return b == sentinel; }),
          "failed second chunk changed the device slot");
  const auto after_ring = tela::Pinned::total_pinned_bytes();

  prime();
  require(up->ready() && tela::Pinned::total_pinned_bytes() == pins, "restore test needs pinned staging");
  const auto restore_error = check::error_of([&] { heap.set_resident(len, stream.get(), tela::HostPin::unpinned); });
  require(restore_error == ring_error && heap.mapped() == 0, "restore must roll back and propagate the read failure");
  const auto after_restore = tela::Pinned::total_pinned_bytes();
  require(UnlockFileEx(raw, 0, 1, 0, &lock), "unlock second chunk");

  lease_and_read();
  require(std::memcmp(back.data(), ref.data() + off, len) == 0, "retry returned different bytes");
  heap.set_resident(len, stream.get(), tela::HostPin::unpinned);
  download(restored);
  require(std::memcmp(back.data(), ref.data() + off, len) == 0, "restore retry returned different bytes");
  std::printf("partial DMA: %zu bytes copied, %zu sentinel; pins baseline=%zu ready=%zu ring_failure=%zu restore_failure=%zu retries=%zu bytes each\n",
              chunk, len - chunk, baseline, pins, after_ring, after_restore, len);
  require(after_ring == baseline && after_restore == baseline, "failed borrowed uploads retained staging pins");
  require(tela::Pinned::total_pinned_bytes() == baseline, "unpinned restore retry retained staging pins");
}

void run_cached_retry(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  os::MappedFile file(path);
  const fs::path moved = path.wstring() + L".moved";
  fs::rename(path, moved);
  struct Cleanup {
    fs::path path;
    ~Cleanup() { std::error_code ec; fs::remove(path, ec); }
  } cleanup{moved};
  {
    std::ofstream replacement(path, std::ios::binary);
    replacement.put('!');
    require(bool(replacement), "replace test pathname");
  }

  EnvRestore guard("TELA_RAM_BUDGET");
  os::set_env("TELA_RAM_BUDGET", "1mb");
  tela::PinnedUploader up("test_streamed_pageable");
  auto stream = tela::gpu::Stream::create();
  constexpr std::size_t off = 137;
  constexpr std::size_t len = tela::PinnedUploader::k_host_bounce_bytes + 513;
  tela::Arena dev;
  dev.resize(len);
  const auto pinned = tela::Pinned::total_pinned_bytes();
  auto upload = [&](std::size_t n) {
    up.upload_streamed(dev.at(0), {file.data() + off, 0, n, &file}, stream.get());
  };
  {
    HANDLE raw = CreateFileW(moved.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(raw != INVALID_HANDLE_VALUE, "open test lock handle");
    std::unique_ptr<void, decltype(&CloseHandle)> handle(raw, CloseHandle);
    OVERLAPPED lock{};
    lock.Offset = static_cast<DWORD>(off);
    require(LockFileEx(raw, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &lock),
            "lock first byte of streamed span");
    for (const std::size_t n : {std::size_t(19), len}) {
      const auto error = check::error_of([&] { upload(n); });
      require(error.find("ReadFile cached") != std::string::npos, "locked byte must fail via cached ReadFile");
    }
    require(UnlockFileEx(raw, 0, 1, 0, &lock), "unlock streamed span");
  }

  std::vector<std::byte> back(len);
  for (int replay = 0; replay < 2; ++replay) {
    upload(len);
    CUDA_CHECK(cudaMemcpyAsync(back.data(), dev.at(0), len, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    require(std::memcmp(back.data(), ref.data() + off, len) == 0, "pageable chunk retry read wrong file or offset");
    require(!up.ready() && tela::Pinned::total_pinned_bytes() == pinned, "pageable retry acquired locked pages");
    up.release_staging();
  }
}
#endif

void run_download_roundtrip(const std::vector<std::uint8_t>& ref) {
  constexpr std::size_t k_slot_bytes = std::size_t(4) << 20;
  constexpr std::size_t k_bytes = (std::size_t(9) << 20) + 321;
  tela::PinnedUploader up("test_core_io_download", k_slot_bytes, 4);
  tela::Arena dev;
  dev.resize(k_bytes);
  tela::gpu::Stream stream = tela::gpu::Stream::create(true);
  up.upload(dev.at(0), ref.data(), k_bytes, stream.get());
  std::vector<std::uint8_t> back(k_bytes, 0);
  up.download(back.data(), dev.at(0), k_bytes, stream.get());
  require(up.ready(), "PinnedUploader::download exercised staged pinned path");
  require(std::memcmp(back.data(), ref.data(), k_bytes) == 0, "PinnedUploader::download bit-exact parity");
  up.release_staging();
}

}

int main() {
  return test_gpu::run("core_io", [] {
    constexpr std::size_t k_file_bytes = (std::size_t(73) << 20) + 123;
    std::vector<std::uint8_t> ref(k_file_bytes);
    for (std::size_t i = 0; i < k_file_bytes; ++i) {
      ref[i] = static_cast<std::uint8_t>((i * 131 + (i >> 12) * 17 + 5) & 0xff);
    }

    const fs::path path = io_scratch_dir() / ("tela_core_io_" + std::to_string(os::process_id()) + ".bin");
    {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(ref.data()), static_cast<std::streamsize>(ref.size()));
      require(static_cast<bool>(out), "write 73 MiB test file");
    }

    try {
      run_parity_case(path, ref, false);
      run_parity_case(path, ref, true);
      run_edge_cases(path, ref);
      run_download_roundtrip(ref);
#ifdef _WIN32
      run_partial_upload_retry(path, ref);
      run_cached_retry(path, ref);
#endif
    } catch (...) {
      std::error_code ec;
      fs::remove(path, ec);
      throw;
    }

    std::error_code ec;
    fs::remove(path, ec);
  });
}
