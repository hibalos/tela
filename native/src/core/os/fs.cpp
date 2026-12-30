#include "core/os.h"

#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <winioctl.h>
#  include <io.h>
#else
#  include <cerrno>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace tela::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_direct_align_min_bytes = 4096;
#ifdef _WIN32
constexpr std::size_t k_cached_probe_min_bytes = std::size_t(256) << 10;

HANDLE thread_overlapped_event() {
  struct ThreadEvent {
    HANDLE handle = nullptr;
    ~ThreadEvent() noexcept {
      if (handle) CloseHandle(handle);
    }
  };
  thread_local ThreadEvent ev{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
  if (!ev.handle) ev.handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  return ev.handle;
}

std::size_t read_overlapped(HANDLE h, const fs::path& path, const char* tag, std::size_t offset_bytes, void* dst,
                            std::size_t req_bytes, std::size_t expected_bytes, std::size_t align,
                            bool* invalid_param_out) {
  HANDLE ev = thread_overlapped_event();
  if (!ev) throw std::runtime_error(parse::utf8_from_path(path) + ": CreateEventW failed");
  constexpr std::size_t k_max_win_read_bytes = std::size_t(64) << 20;
  std::size_t done = 0;
  while (done < expected_bytes) {
    const std::size_t req = std::min(req_bytes - done, k_max_win_read_bytes);
    ResetEvent(ev);
    OVERLAPPED ov{};
    const std::uint64_t pos = static_cast<std::uint64_t>(offset_bytes + done);
    ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
    ov.hEvent = ev;
    DWORD got = 0;
    // Win32 async OVERLAPPED: lpNumberOfBytesRead must be nullptr (UB on pending I/O).
    const BOOL ok = ReadFile(h, static_cast<std::byte*>(dst) + done, static_cast<DWORD>(req), nullptr, &ov);
    DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    if (ok || err == ERROR_IO_PENDING) {
      err = GetOverlappedResult(h, &ov, &got, TRUE) ? ERROR_SUCCESS : GetLastError();
    }
    if (err != ERROR_SUCCESS) {
      if (err == ERROR_HANDLE_EOF && done + got >= expected_bytes) {
        done += got;
        break;
      }
      if (err == ERROR_INVALID_PARAMETER && invalid_param_out) {
        *invalid_param_out = true;
        return done;
      }
      throw std::runtime_error(parse::utf8_from_path(path) + ": ReadFile " + tag + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) throw std::runtime_error(parse::utf8_from_path(path) + ": unexpected short read in " + tag);
    done += got;
    if (align > 0 && done < expected_bytes && (done & (align - 1)) != 0) return done;
  }
  return done;
}
#endif

void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept {
  if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
  struct WinMemRange {
    PVOID virtual_address;
    SIZE_T number_of_bytes;
  };
  using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, WinMemRange*, ULONG);
  static const PrefetchFn prefetch_vm = []() noexcept -> PrefetchFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
  }();
  if (prefetch_vm) {
    WinMemRange entry{const_cast<std::byte*>(ptr), bytes};
    (void)prefetch_vm(GetCurrentProcess(), 1, &entry, 0);
  }
#else
  const std::size_t pg = page_size_bytes();
  const auto raw = reinterpret_cast<std::uintptr_t>(ptr);
  const std::uintptr_t aligned = raw & ~(static_cast<std::uintptr_t>(pg) - 1u);
  const std::size_t len = bytes + static_cast<std::size_t>(raw - aligned);
  (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
#endif
}

}

struct MappedFile::DirectState {
  std::once_flag open_once;
  std::atomic<std::size_t> align_bytes{0};
#ifdef _WIN32
  std::once_flag cached_open_once;
  void* direct_handle = nullptr;
  void* cached_handle = nullptr;
  std::once_flag cache_once;
  bool warm_cached = false;
#else
  int direct_fd = -1;
#  ifdef __linux__
  std::once_flag cached_open_once;
  std::atomic<int> cached_fd{-1};
  std::once_flag cache_fit_once;
  bool cold_use_cached = false;
#  endif
#endif
  ~DirectState() noexcept {
#ifdef _WIN32
    if (direct_handle && direct_handle != INVALID_HANDLE_VALUE) CloseHandle(static_cast<HANDLE>(direct_handle));
    if (cached_handle && cached_handle != INVALID_HANDLE_VALUE) CloseHandle(static_cast<HANDLE>(cached_handle));
#else
    if (direct_fd >= 0) ::close(direct_fd);
#  ifdef __linux__
    const int cfd = cached_fd.load(std::memory_order_acquire);
    if (cfd >= 0) ::close(cfd);
#  endif
#endif
  }
};

MappedFile::MappedFile() noexcept = default;

MappedFile::MappedFile(const fs::path& path) : path_(path) {
  auto direct = std::make_unique<DirectState>();
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_OVERLAPPED, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot open (win32 error " + std::to_string(GetLastError()) + ")");
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(file, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
      GetFileType(file) != FILE_TYPE_DISK) {
    CloseHandle(file);
    throw std::runtime_error(parse::utf8_from_path(path) + ": not a regular file");
  }
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot stat (win32 error " + std::to_string(err) + ")");
  }
  size_ = static_cast<std::size_t>(li.QuadPart);
  if (size_ == 0) { CloseHandle(file); return; }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(parse::utf8_from_path(path) + ": CreateFileMappingW failed (win32 error " + std::to_string(err) + ")");
  }
  void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    const DWORD err = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    throw std::runtime_error(parse::utf8_from_path(path) + ": MapViewOfFile failed (win32 error " + std::to_string(err) + ")");
  }
  data_ = static_cast<const std::byte*>(view);
  file_handle_ = file;
  map_handle_ = map;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error(parse::utf8_from_path(path) + ": cannot open: " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot stat: " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error(parse::utf8_from_path(path) + ": not a regular file");
  }
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    return;
  }
  void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);
  if (view == MAP_FAILED) {
    size_ = 0;
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot map: " + std::strerror(err));
  }
  data_ = static_cast<const std::byte*>(view);
#endif
  direct_ = std::move(direct);
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)),
#endif
      direct_(std::move(other.direct_)) {
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  close();
  path_ = std::move(other.path_);
  data_ = std::exchange(other.data_, nullptr);
  size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
  file_handle_ = std::exchange(other.file_handle_, nullptr);
  map_handle_ = std::exchange(other.map_handle_, nullptr);
#endif
  direct_ = std::move(other.direct_);
  return *this;
}

void MappedFile::close() noexcept {
  direct_.reset();
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_) {
    ::munmap(const_cast<std::byte*>(data_), size_);
    data_ = nullptr;
  }
#endif
  size_ = 0;
  path_.clear();
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
  if (offset == 0 && bytes == 0) trim_working_set(std::size_t(256) << 20);
#else
  if (!data_ || size_ == 0 || offset >= size_) return;
  const std::size_t pg = page_size_bytes();
  const std::size_t begin = (offset + pg - 1) / pg * pg;
  const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
  if (begin < end) {
    ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#ifdef __linux__
    if (direct_ && !path_.empty()) {
      const int existing = direct_->cached_fd.load(std::memory_order_acquire);
      if (existing >= 0) {
        (void)::posix_fadvise(existing, static_cast<off_t>(begin), static_cast<off_t>(end - begin),
                              POSIX_FADV_DONTNEED);
      } else {
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
          (void)::posix_fadvise(fd, static_cast<off_t>(begin), static_cast<off_t>(end - begin),
                                POSIX_FADV_DONTNEED);
          ::close(fd);
        }
      }
    }
#endif
  }
#endif
}

struct AsyncPrefaulter::State {
  std::atomic<bool> stop{false};
  std::atomic<bool> finished{false};
  std::atomic<std::size_t> active_workers{0};
  std::atomic<std::size_t> prefaulted_bytes{0};
  std::vector<std::thread> workers;

  ~State() noexcept {
    stop.store(true, std::memory_order_release);
    for (std::thread& t : workers) {
      if (t.joinable()) t.join();
    }
  }
};

AsyncPrefaulter::AsyncPrefaulter() noexcept = default;
AsyncPrefaulter::~AsyncPrefaulter() noexcept { stop(); }
AsyncPrefaulter::AsyncPrefaulter(AsyncPrefaulter&& other) noexcept = default;

AsyncPrefaulter& AsyncPrefaulter::operator=(AsyncPrefaulter&& other) noexcept {
  if (this != &other) {
    stop();
    state_ = std::move(other.state_);
  }
  return *this;
}

void AsyncPrefaulter::stop() noexcept { state_.reset(); }

bool AsyncPrefaulter::active() const noexcept {
  return state_ != nullptr && !state_->finished.load(std::memory_order_acquire) &&
         !state_->stop.load(std::memory_order_acquire);
}

bool AsyncPrefaulter::finished() const noexcept {
  return state_ != nullptr && state_->finished.load(std::memory_order_acquire);
}

std::size_t AsyncPrefaulter::prefaulted_bytes() const noexcept {
  return state_ != nullptr ? state_->prefaulted_bytes.load(std::memory_order_relaxed) : 0;
}

void AsyncPrefaulter::start(std::vector<PrefaultRange> ranges) {
  stop();
  std::vector<PrefaultRange> valid;
  valid.reserve(ranges.size());
  std::size_t total_bytes = 0;
  for (const PrefaultRange& r : ranges) {
    if (r.data != nullptr && r.bytes > 0) {
      valid.push_back(r);
      total_bytes += r.bytes;
    }
  }
  if (valid.empty()) return;

  auto st = std::make_unique<State>();
  constexpr std::size_t k_parallel_min_bytes = std::size_t{256} << 20;
  const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
  const std::size_t n_workers =
      total_bytes >= k_parallel_min_bytes ? std::clamp<std::size_t>(hw / 4, 1, 4) : 1;
  const std::size_t pg = page_size_bytes();

  std::vector<std::vector<PrefaultRange>> shards(n_workers);
  const std::size_t stripe_bytes = round_up(div_up(total_bytes, n_workers), pg);
  std::size_t worker_idx = 0;
  std::size_t worker_rem = stripe_bytes;
  for (const PrefaultRange& r : valid) {
    std::size_t off = 0;
    while (off < r.bytes) {
      if (worker_rem == 0 && worker_idx + 1 < n_workers) {
        ++worker_idx;
        worker_rem = stripe_bytes;
      }
      const std::size_t take = (worker_idx + 1 < n_workers)
                                   ? std::min(r.bytes - off, worker_rem)
                                   : (r.bytes - off);
      shards[worker_idx].push_back(PrefaultRange{r.data + off, take});
      off += take;
      worker_rem = take <= worker_rem ? (worker_rem - take) : 0;
    }
  }

  std::size_t launched = 0;
  for (const auto& s : shards) {
    if (!s.empty()) ++launched;
  }
  st->active_workers.store(launched, std::memory_order_release);
  st->workers.reserve(launched);

  State* const raw_st = st.get();
  for (std::size_t w = 0; w < n_workers; ++w) {
    if (shards[w].empty()) continue;
    st->workers.emplace_back([raw_st, pg, work = std::move(shards[w])]() noexcept {
      constexpr std::size_t k_chunk = std::size_t{16} << 20;
      volatile std::uint8_t sink = 0;
      std::uint8_t acc = 0;
      for (const PrefaultRange& r : work) {
        if (raw_st->stop.load(std::memory_order_acquire)) break;
        for (std::size_t off = 0; off < r.bytes; off += k_chunk) {
          if (raw_st->stop.load(std::memory_order_acquire)) break;
          const std::size_t len = std::min(k_chunk, r.bytes - off);
          if (off == 0) advise_willneed_ptr(r.data, len);
          if (off + len < r.bytes) {
            const std::size_t next_len = std::min(k_chunk, r.bytes - (off + len));
            advise_willneed_ptr(r.data + off + len, next_len);
          }
          const auto* base = reinterpret_cast<const volatile std::uint8_t*>(r.data + off);
          std::size_t touched = 0;
          std::size_t pages_since_check = 0;
          for (std::size_t p = 0; p < len; p += pg) {
            acc ^= base[p];
            touched += std::min(pg, len - p);
            if (++pages_since_check >= 256) {
              pages_since_check = 0;
              raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
              touched = 0;
              if (raw_st->stop.load(std::memory_order_relaxed)) break;
            }
          }
          if (touched > 0) {
            raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
          }
        }
      }
      sink = acc;
      (void)sink;
      if (raw_st->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
          !raw_st->stop.load(std::memory_order_acquire)) {
        raw_st->finished.store(true, std::memory_order_release);
      }
    });
  }
  state_ = std::move(st);
}

std::optional<std::size_t> MappedFile::offset_of(const void* ptr, std::size_t bytes) const noexcept {
  if (!data_ || size_ == 0 || !ptr) return std::nullopt;
  const auto base = reinterpret_cast<std::uintptr_t>(data_);
  const auto p = reinterpret_cast<std::uintptr_t>(ptr);
  if (p < base) return std::nullopt;
  const std::size_t off = static_cast<std::size_t>(p - base);
  if (off > size_ || bytes > size_ - off) return std::nullopt;
  return off;
}

bool MappedFile::is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept {
  if (!data_ || size_ == 0 || offset_bytes >= size_) return false;
#ifdef _WIN32
  (void)offset_bytes;
  (void)bytes;
  if (!direct_) return false;
  if (size_ < k_cached_probe_min_bytes) return true;
  std::call_once(direct_->cache_once, [&] {
    try {
      const std::size_t probe_off = size_ / 2;
      const std::size_t probe_bytes = std::min<std::size_t>(std::size_t(1) << 20, size_ - probe_off);
      std::vector<std::byte> scratch(probe_bytes);
      const auto t0 = std::chrono::steady_clock::now();
      std::memcpy(scratch.data(), data_ + probe_off, probe_bytes);
      volatile std::uint64_t sink = 0;
      std::uint64_t acc = 0;
      for (std::size_t i = 0; i < probe_bytes; i += 4096) acc ^= static_cast<std::uint64_t>(scratch[i]);
      sink = acc;
      (void)sink;
      const auto elapsed_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
      direct_->warm_cached = elapsed_ns * (std::size_t(1) << 20) < 250000ULL * probe_bytes;
    } catch (...) {
      direct_->warm_cached = false;
    }
  });
  return direct_->warm_cached;
#elif defined(__linux__)
  const std::size_t len = (bytes == 0 || bytes > size_ - offset_bytes) ? (size_ - offset_bytes) : bytes;
  const std::size_t pg = page_size_bytes();
  const std::size_t first_pg = offset_bytes / pg;
  const std::size_t last_pg = (offset_bytes + len - 1) / pg;
  const std::size_t total_pgs = last_pg - first_pg + 1;
  constexpr std::size_t k_samples = 16;
  if (total_pgs <= k_samples) {
    unsigned char vec[k_samples] = {};
    if (::mincore(const_cast<std::byte*>(data_) + first_pg * pg, total_pgs * pg, vec) != 0) return true;
    std::size_t resident = 0;
    for (std::size_t i = 0; i < total_pgs; ++i) resident += (vec[i] & 1u);
    return resident * 2 >= total_pgs;
  }
  std::size_t resident = 0;
  for (std::size_t i = 0; i < k_samples; ++i) {
    const std::size_t p = first_pg + (i * (total_pgs - 1)) / (k_samples - 1);
    unsigned char v = 0;
    if (::mincore(const_cast<std::byte*>(data_) + p * pg, pg, &v) != 0) return true;
    resident += (v & 1u);
  }
  return resident * 2 >= k_samples;
#else
  (void)offset_bytes;
  (void)bytes;
  return true;
#endif
}

std::size_t MappedFile::direct_align_bytes() const noexcept {
  if (!direct_ || size_ == 0 || path_.empty()) return 0;
  std::call_once(direct_->open_once, [&] {
#ifdef _WIN32
    HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      std::size_t align = k_direct_align_min_bytes;
      FILE_STORAGE_INFO storage{};
      if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
          storage.LogicalBytesPerSector > align) {
        const std::size_t sector = static_cast<std::size_t>(storage.LogicalBytesPerSector);
        if ((sector & (sector - 1)) == 0) align = sector;
      }
      direct_->direct_handle = h;
      direct_->align_bytes.store(align, std::memory_order_release);
    }
#elif defined(O_DIRECT)
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd >= 0) {
      direct_->direct_fd = fd;
      direct_->align_bytes.store(k_direct_align_min_bytes, std::memory_order_release);
    }
#endif
  });
  return direct_->align_bytes.load(std::memory_order_acquire);
}

void MappedFile::read_direct(std::size_t aligned_offset_bytes, void* aligned_dst, std::size_t aligned_bytes) const {
  if (aligned_bytes == 0) return;
  if (!aligned_dst) throw std::invalid_argument("MappedFile::read_direct: null dst");
  if (!data_ || size_ == 0 || aligned_offset_bytes >= size_)
    throw std::out_of_range("MappedFile::read_direct: offset past end");

  const std::size_t expected = std::min(aligned_bytes, size_ - aligned_offset_bytes);
  auto fallback_copy = [&](std::size_t done) {
    if (done < expected) {
      copy_stream(static_cast<std::byte*>(aligned_dst) + done, data_ + aligned_offset_bytes + done, expected - done);
    }
  };

  const std::size_t align = direct_align_bytes();
  if (align == 0 || (aligned_offset_bytes & (align - 1)) != 0 || (aligned_bytes & (align - 1)) != 0 ||
      (reinterpret_cast<std::uintptr_t>(aligned_dst) & (align - 1)) != 0) {
    fallback_copy(0);
    return;
  }

#ifdef _WIN32
  HANDLE h = static_cast<HANDLE>(direct_->direct_handle);
  if (!h || h == INVALID_HANDLE_VALUE) {
    fallback_copy(0);
    return;
  }
  bool invalid_param = false;
  const std::size_t done = read_overlapped(h, path_, "NO_BUFFERING", aligned_offset_bytes, aligned_dst, aligned_bytes,
                                           expected, align, &invalid_param);
  if (invalid_param) direct_->align_bytes.store(0, std::memory_order_release);
  if (invalid_param || done < expected) fallback_copy(done);
#else
  const int fd = direct_->direct_fd;
  if (fd < 0) {
    fallback_copy(0);
    return;
  }
  const std::size_t max_req = std::size_t(0x7ffff000ULL) & ~(align - 1);
  std::size_t done = 0;
  while (done < expected) {
    const std::size_t req = std::min(aligned_bytes - done, max_req);
    const ssize_t n =
        ::pread(fd, static_cast<std::byte*>(aligned_dst) + done, req, static_cast<off_t>(aligned_offset_bytes + done));
    if (n > 0) {
      done += static_cast<std::size_t>(n);
      if (done < expected && (done & (align - 1)) != 0) {
        fallback_copy(done);
        return;
      }
      continue;
    }
    if (n == 0) throw std::runtime_error(parse::utf8_from_path(path_) + ": unexpected EOF in read_direct");
    if (errno == EINTR) continue;
    if (errno == EINVAL) {
      direct_->align_bytes.store(0, std::memory_order_release);
      fallback_copy(done);
      return;
    }
    throw std::runtime_error(parse::utf8_from_path(path_) + ": pread O_DIRECT failed: " + std::strerror(errno));
  }
#endif
}

bool MappedFile::prefers_file_backed_tail(std::size_t need_bytes) noexcept {
  return prefers_nvme_spill(need_bytes);
}

bool MappedFile::prefers_cached_read() const noexcept {
#if defined(_WIN32) || defined(__linux__)
  return direct_ && size_ > 0 && !path_.empty();
#else
  return false;
#endif
}

bool MappedFile::prefers_cached_read_cold() const noexcept {
#ifdef __linux__
  if (is_wddm_host()) return false;
  if (!direct_ || size_ == 0 || path_.empty()) return false;
  std::call_once(direct_->cache_fit_once, [&] {
    direct_->cold_use_cached = plan_host_tier(size_, 0, probe_host_budget(false)) != HostTier::disk;
  });
  return direct_->cold_use_cached;
#else
  return false;
#endif
}

void MappedFile::read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const {
  if (bytes == 0) return;
  if (!dst) throw std::invalid_argument("MappedFile::read_cached: null dst");
  if (!data_ || size_ == 0 || offset_bytes > size_ || bytes > size_ - offset_bytes)
    throw std::out_of_range("MappedFile::read_cached: range past end");
#ifdef _WIN32
  std::call_once(direct_->cached_open_once, [&] {
    HANDLE h = ReOpenFile(file_handle_, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN);
    if (h != INVALID_HANDLE_VALUE) direct_->cached_handle = h;
  });
  HANDLE h = direct_->cached_handle ? direct_->cached_handle : file_handle_;
  (void)read_overlapped(h, path_, "cached", offset_bytes, dst, bytes, bytes, 0, nullptr);
#else
#ifdef __linux__
  if (direct_ && !path_.empty()) {
    std::call_once(direct_->cached_open_once, [&] {
      const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        direct_->cached_fd.store(fd, std::memory_order_release);
      }
    });
    const int fd = direct_->cached_fd.load(std::memory_order_acquire);
    if (fd >= 0) {
      auto* out = static_cast<std::byte*>(dst);
      std::size_t rem = bytes;
      std::size_t off = offset_bytes;
      while (rem > 0) {
        const std::size_t want = std::min<std::size_t>(rem, std::size_t(1) << 30);
        const ssize_t got = ::pread(fd, out, want, static_cast<off_t>(off));
        if (got < 0) {
          if (errno == EINTR) continue;
          throw std::runtime_error(parse::utf8_from_path(path_) + ": pread cached failed: " + std::strerror(errno));
        }
        if (got == 0) throw std::runtime_error(parse::utf8_from_path(path_) + ": unexpected EOF in read_cached");
        out += got;
        off += static_cast<std::size_t>(got);
        rem -= static_cast<std::size_t>(got);
      }
      return;
    }
  }
#endif
  copy_stream(dst, data_ + offset_bytes, bytes);
#endif
}

std::FILE* open_file_write(const fs::path& path) noexcept {
#ifdef _WIN32
  return ::_wfopen(path.c_str(), L"wb");
#else
  return std::fopen(path.c_str(), "wb");
#endif
}

void sync_file(std::FILE* fp, const fs::path& path) {
  if (!fp) throw std::runtime_error(parse::utf8_from_path(path) + ": null file handle");
#ifdef _WIN32
  const int fd = ::_fileno(fp);
  if (fd < 0 || ::_commit(fd) != 0) throw std::runtime_error(parse::utf8_from_path(path) + ": _commit failed");
#else
  const int fd = ::fileno(fp);
  if (fd < 0 || ::fsync(fd) != 0) throw std::runtime_error(parse::utf8_from_path(path) + ": fsync failed");
#endif
}

DirectWriter::DirectWriter(const fs::path& path, std::size_t preallocate_bytes, bool allow_sparse) : path_(path) {
  if (preallocate_bytes == 0 || (preallocate_bytes & (k_align_bytes - 1)) != 0)
    throw std::invalid_argument("DirectWriter: preallocate_bytes must be a positive 4096B multiple");
#ifdef _WIN32
  HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                         FILE_FLAG_NO_BUFFERING, nullptr);
  bool direct = (h != INVALID_HANDLE_VALUE);
  if (!direct && GetLastError() == ERROR_INVALID_PARAMETER) {
    h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL, nullptr);
  }
  if (h == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("DirectWriter: cannot create " + parse::utf8_from_path(path) + " (win32 error " +
                             std::to_string(GetLastError()) + "); pass --spill-dir <dir>");
  }
  DWORD sparse_ret = 0;
  const bool sparse =
      allow_sparse && DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &sparse_ret, nullptr) != 0;
  LARGE_INTEGER li{};
  li.QuadPart = static_cast<LONGLONG>(preallocate_bytes);
  if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
    const DWORD err = GetLastError();
    CloseHandle(h);
    throw std::runtime_error("DirectWriter: resize failed for " + parse::utf8_from_path(path) + " (win32 error " +
                             std::to_string(err) + "); pass --spill-dir <dir>");
  }
  handle_ = h;
  capacity_bytes_ = preallocate_bytes;
  is_direct_.store(direct, std::memory_order_release);
  is_sparse_ = sparse;
#else
  int fd = -1;
#ifdef __linux__
  fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
  if (fd >= 0) {
    is_direct_.store(true, std::memory_order_release);
  } else if (errno == EINVAL || errno == EOPNOTSUPP) {
    fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
    is_direct_.store(false, std::memory_order_release);
  }
#else
  fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
  is_direct_.store(false, std::memory_order_release);
#endif
  if (fd < 0) {
    throw std::runtime_error("DirectWriter: cannot create " + parse::utf8_from_path(path) + ": " +
                             std::strerror(errno) + "; pass --spill-dir <dir>");
  }
  if (::ftruncate(fd, static_cast<off_t>(preallocate_bytes)) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("DirectWriter: ftruncate failed for " + parse::utf8_from_path(path) + ": " +
                             std::strerror(err) + "; pass --spill-dir <dir>");
  }
  fd_ = fd;
  capacity_bytes_ = preallocate_bytes;
  is_sparse_ = allow_sparse;
#endif
}

DirectWriter::~DirectWriter() noexcept { close(); }

DirectWriter::DirectWriter(DirectWriter&& other) noexcept
    : path_(std::move(other.path_)),
#ifdef _WIN32
      handle_(std::exchange(other.handle_, nullptr)),
#else
      fd_(std::exchange(other.fd_, -1)),
#endif
      capacity_bytes_(std::exchange(other.capacity_bytes_, 0)),
      is_direct_(other.is_direct_.exchange(false, std::memory_order_acq_rel)),
      is_sparse_(std::exchange(other.is_sparse_, false)) {}

DirectWriter& DirectWriter::operator=(DirectWriter&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
#ifdef _WIN32
    handle_ = std::exchange(other.handle_, nullptr);
#else
    fd_ = std::exchange(other.fd_, -1);
#endif
    capacity_bytes_ = std::exchange(other.capacity_bytes_, 0);
    is_direct_.store(other.is_direct_.exchange(false, std::memory_order_acq_rel), std::memory_order_release);
    is_sparse_ = std::exchange(other.is_sparse_, false);
  }
  return *this;
}

void DirectWriter::close() noexcept {
#ifdef _WIN32
  if (handle_) {
    CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
  }
#else
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  capacity_bytes_ = 0;
  is_direct_.store(false, std::memory_order_release);
  is_sparse_ = false;
}

void DirectWriter::pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf, std::size_t aligned_bytes) {
  if (aligned_bytes == 0) return;
  const auto* p = static_cast<const std::byte*>(aligned_buf);
#ifdef _WIN32
  std::size_t done = 0;
  while (done < aligned_bytes) {
    const DWORD req = static_cast<DWORD>(std::min<std::size_t>(aligned_bytes - done, std::size_t(64) << 20));
    OVERLAPPED ov{};
    const std::uint64_t pos = static_cast<std::uint64_t>(aligned_offset + done);
    ov.Offset = static_cast<DWORD>(pos & 0xffffffffULL);
    ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
    DWORD wrote = 0;
    if (!WriteFile(static_cast<HANDLE>(handle_), p + done, req, &wrote, &ov) || wrote == 0) {
      throw std::runtime_error("DirectWriter: write failed for " + parse::utf8_from_path(path_) + " (win32 error " +
                               std::to_string(GetLastError()) + "); pass --spill-dir <dir>");
    }
    done += wrote;
  }
#else
  constexpr std::size_t k_max_req = std::size_t(64) << 20;
  std::size_t done = 0;
  while (done < aligned_bytes) {
    const std::size_t req = std::min(aligned_bytes - done, k_max_req);
    const ssize_t n = ::pwrite(fd_, p + done, req, static_cast<off_t>(aligned_offset + done));
    if (n > 0) {
      done += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
#ifdef __linux__
    if (n < 0 && errno == EINVAL && is_direct_.exchange(false, std::memory_order_acq_rel)) {
      const int flags = ::fcntl(fd_, F_GETFL);
      if (flags >= 0) (void)::fcntl(fd_, F_SETFL, flags & ~O_DIRECT);
      continue;
    }
#endif
    const int err = n < 0 ? errno : EIO;
    throw std::runtime_error("DirectWriter: pwrite failed for " + parse::utf8_from_path(path_) + ": " +
                             std::strerror(err) + "; pass --spill-dir <dir>");
  }
#endif
}

void DirectWriter::write_at(std::size_t aligned_offset, const void* src, std::size_t bytes) {
  if (bytes == 0) return;
  if ((aligned_offset & (k_align_bytes - 1)) != 0)
    throw std::invalid_argument("DirectWriter::write_at: offset must be 4096B aligned");
  if (!src) throw std::invalid_argument("DirectWriter::write_at: null source");
  if (bytes > std::numeric_limits<std::size_t>::max() - (k_align_bytes - 1))
    throw std::overflow_error("DirectWriter::write_at: byte size overflow");
  const std::size_t aligned_bytes = round_up(bytes, k_align_bytes);
  if (aligned_offset > capacity_bytes_ || aligned_bytes > capacity_bytes_ - aligned_offset)
    throw std::out_of_range("DirectWriter::write_at: write exceeds preallocated capacity");
  const auto* p = static_cast<const std::byte*>(src);
  const bool src_aligned = (reinterpret_cast<std::uintptr_t>(p) & (k_align_bytes - 1)) == 0;
  if (src_aligned || !is_direct_.load(std::memory_order_acquire)) {
    const std::size_t full = bytes & ~(k_align_bytes - 1);
    if (full > 0) pwrite_aligned(aligned_offset, p, full);
    const std::size_t rem = bytes - full;
    if (rem > 0) {
      alignas(k_align_bytes) std::byte tail[k_align_bytes]{};
      std::memcpy(tail, p + full, rem);
      pwrite_aligned(aligned_offset + full, tail, k_align_bytes);
    }
    return;
  }
  constexpr std::size_t k_bounce = std::size_t(4) << 20;
  const std::size_t buf_bytes = std::min(round_up(bytes, k_align_bytes), k_bounce);
  auto* bounce = static_cast<std::byte*>(alloc_host(buf_bytes));
  struct FreeGuard {
    std::byte* ptr;
    std::size_t n;
    ~FreeGuard() noexcept { free_host(ptr, n); }
  } guard{bounce, buf_bytes};
  for (std::size_t off = 0; off < bytes; off += buf_bytes) {
    const std::size_t chunk = std::min(buf_bytes, bytes - off);
    const std::size_t aligned_chunk = round_up(chunk, k_align_bytes);
    std::memcpy(bounce, p + off, chunk);
    if (aligned_chunk > chunk) std::memset(bounce + chunk, 0, aligned_chunk - chunk);
    pwrite_aligned(aligned_offset + off, bounce, aligned_chunk);
  }
}

void DirectWriter::flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept {
  if (is_direct_.load(std::memory_order_acquire) || aligned_bytes == 0) return;
#ifdef _WIN32
  (void)aligned_offset;
  trim_working_set(std::size_t(256) << 20);
#elif defined(__linux__)
  if (fd_ >= 0) {
    (void)::sync_file_range(fd_, static_cast<off64_t>(aligned_offset), static_cast<off64_t>(aligned_bytes),
                            SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
    (void)::posix_fadvise(fd_, static_cast<off_t>(aligned_offset), static_cast<off_t>(aligned_bytes),
                          POSIX_FADV_DONTNEED);
  }
#else
  (void)aligned_offset;
#endif
}

void atomic_replace(const fs::path& tmp, const fs::path& final_path, bool accept_existing_on_race) {
#ifdef _WIN32
  DWORD err = ERROR_SUCCESS;
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0A00 && defined(FILE_RENAME_FLAG_POSIX_SEMANTICS) && \
    defined(FILE_RENAME_FLAG_REPLACE_IF_EXISTS)
  auto try_posix_rename = [&](DWORD& posix_err) -> bool {
    std::error_code abs_ec;
    const fs::path abs_dst = fs::absolute(final_path, abs_ec);
    const std::wstring dst = (abs_ec ? final_path : abs_dst).wstring();
    if (dst.empty()) return false;
    const std::size_t name_bytes = dst.size() * sizeof(wchar_t);
    std::vector<std::byte> buf(offsetof(FILE_RENAME_INFO, FileName) + name_bytes + sizeof(wchar_t), std::byte{0});
    HANDLE h = ::CreateFileW(tmp.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                             OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) { posix_err = ::GetLastError(); return false; }
    auto* info = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
    info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
    info->FileNameLength = static_cast<DWORD>(name_bytes);
    std::memcpy(info->FileName, dst.data(), name_bytes);
    const BOOL ok = ::SetFileInformationByHandle(h, FileRenameInfoEx, info, static_cast<DWORD>(buf.size()));
    posix_err = ok ? ERROR_SUCCESS : ::GetLastError();
    (void)::CloseHandle(h);
    return ok != 0;
  };
  bool allow_posix = true;
#endif
  for (int attempt = 0; attempt < 4; ++attempt) {
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0A00 && defined(FILE_RENAME_FLAG_POSIX_SEMANTICS) && \
    defined(FILE_RENAME_FLAG_REPLACE_IF_EXISTS)
    if (allow_posix) {
      DWORD posix_err = ERROR_SUCCESS;
      if (try_posix_rename(posix_err)) return;
      if (posix_err == ERROR_INVALID_PARAMETER || posix_err == ERROR_NOT_SUPPORTED ||
          posix_err == ERROR_INVALID_FUNCTION) allow_posix = false;
    }
#endif
    if (::MoveFileExW(tmp.c_str(), final_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return;
    err = ::GetLastError();
    if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
    if (attempt + 1 < 4) ::Sleep(static_cast<DWORD>(25 * (attempt + 1)));
  }
  std::error_code ec;
  const bool race_err = err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION || err == ERROR_ALREADY_EXISTS;
  if (accept_existing_on_race && race_err && fs::is_regular_file(final_path, ec) &&
      fs::file_size(final_path, ec) >= 8 && !ec) {
    fs::remove(tmp, ec);
    return;
  }
  throw std::runtime_error(parse::utf8_from_path(tmp) + ": MoveFileExW failed (win32 error " + std::to_string(err) + ")");
#else
  (void)accept_existing_on_race;
  std::error_code ec;
  fs::rename(tmp, final_path, ec);
  if (ec) throw std::runtime_error(parse::utf8_from_path(tmp) + ": rename failed: " + ec.message());
#endif
}

bool is_executable(const fs::path& path) noexcept {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec)) return false;
#ifdef _WIN32
  return true;
#else
  return ::access(path.c_str(), X_OK) == 0;
#endif
}

namespace {

bool parse_u64_token(std::string_view sv, std::uint64_t& out) noexcept {
  if (sv.empty()) return false;
  const auto [end, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
  return ec == std::errc{} && end == sv.data() + sv.size();
}

std::optional<std::uint64_t> parse_tmp_pid_token(std::string_view filename) noexcept {
  constexpr std::string_view k_marker = ".tmp.";
  const std::size_t pos = filename.rfind(k_marker);
  if (pos == std::string_view::npos) return std::nullopt;
  const std::string_view rest = filename.substr(pos + k_marker.size());
  const std::size_t dot = rest.find('.');
  std::uint64_t pid = 0, seq = 0;
  if (dot != std::string_view::npos && !parse_u64_token(rest.substr(dot + 1), seq)) return std::nullopt;
  if (!parse_u64_token(dot == std::string_view::npos ? rest : rest.substr(0, dot), pid) || pid == 0)
    return std::nullopt;
  return pid;
}

}  // namespace

std::size_t sweep_stale_temps(const fs::path& cache_dir, std::string_view log_tag) noexcept {
  try {
    std::error_code ec;
    if (cache_dir.empty() || !fs::is_directory(cache_dir, ec) || ec) return 0;
    std::size_t removed = 0;
    for (const auto& entry : fs::directory_iterator(cache_dir, ec)) {
      if (ec) break;
      std::error_code file_ec;
      if (!entry.is_regular_file(file_ec) || file_ec) continue;
      const auto pid_opt = parse_tmp_pid_token(parse::utf8_from_path(entry.path().filename()));
      if (!pid_opt || is_process_alive(*pid_opt)) continue;
      if (fs::remove(entry.path(), file_ec) && !file_ec) ++removed;
    }
    if (removed > 0)
      log(log_tag, std::format("swept {} stale orphan .tmp file(s) from {}", removed, parse::utf8_from_path(cache_dir)));
    return removed;
  } catch (...) {
    return 0;
  }
}

FileReader::FileReader(const fs::path& path) : path_(path) {
#ifdef _WIN32
  HANDLE h = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot open (win32 error " +
                             std::to_string(::GetLastError()) + ")");
  }
  BY_HANDLE_FILE_INFORMATION info{};
  if (!::GetFileInformationByHandle(h, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
      ::GetFileType(h) != FILE_TYPE_DISK) {
    ::CloseHandle(h);
    throw std::runtime_error(parse::utf8_from_path(path) + ": not a regular file");
  }
  LARGE_INTEGER li{};
  if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
    const DWORD err = ::GetLastError();
    ::CloseHandle(h);
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot stat (win32 error " + std::to_string(err) + ")");
  }
  handle_ = h;
  size_bytes_ = static_cast<std::size_t>(li.QuadPart);
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot open: " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(parse::utf8_from_path(path) + ": cannot stat: " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error(parse::utf8_from_path(path) + ": not a regular file");
  }
  fd_ = fd;
  size_bytes_ = static_cast<std::size_t>(st.st_size);
#endif
}

FileReader::~FileReader() noexcept { close(); }

FileReader::FileReader(FileReader&& other) noexcept
    : path_(std::move(other.path_)),
#ifdef _WIN32
      handle_(std::exchange(other.handle_, nullptr)),
#else
      fd_(std::exchange(other.fd_, -1)),
#endif
      size_bytes_(std::exchange(other.size_bytes_, 0)) {
}

FileReader& FileReader::operator=(FileReader&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
#ifdef _WIN32
    handle_ = std::exchange(other.handle_, nullptr);
#else
    fd_ = std::exchange(other.fd_, -1);
#endif
    size_bytes_ = std::exchange(other.size_bytes_, 0);
  }
  return *this;
}

std::size_t FileReader::read_some(std::span<std::byte> dst) {
  if (dst.empty()) return 0;
  if (!is_open()) throw std::runtime_error("FileReader::read_some: file is closed");
#ifdef _WIN32
  const DWORD req = static_cast<DWORD>(std::min<std::size_t>(dst.size(), std::size_t(64) << 20));
  DWORD got = 0;
  if (!::ReadFile(static_cast<HANDLE>(handle_), dst.data(), req, &got, nullptr)) {
    throw std::runtime_error(parse::utf8_from_path(path_) + ": ReadFile failed (win32 error " +
                             std::to_string(::GetLastError()) + ")");
  }
  return static_cast<std::size_t>(got);
#else
  for (;;) {
    const std::size_t req = std::min<std::size_t>(dst.size(), std::size_t(1) << 30);
    const ssize_t n = ::read(fd_, dst.data(), req);
    if (n >= 0) return static_cast<std::size_t>(n);
    if (errno == EINTR) continue;
    throw std::runtime_error(parse::utf8_from_path(path_) + ": read failed: " + std::strerror(errno));
  }
#endif
}

void FileReader::close() noexcept {
#ifdef _WIN32
  if (handle_) {
    ::CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
  }
#else
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_bytes_ = 0;
  path_.clear();
}

}
