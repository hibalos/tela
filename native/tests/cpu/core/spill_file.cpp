#include "common/test_support.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/spill_file_cuda.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sys/stat.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;

struct RamBudgetGuard {
  std::string prev_tela;
  bool had_tela = false;
  RamBudgetGuard() {
    prev_tela = os::env_var("TELA_RAM_BUDGET");
    had_tela = !prev_tela.empty();
  }
  ~RamBudgetGuard() noexcept {
    os::clear_host_ram_budget_bytes();
    if (had_tela) os::set_env("TELA_RAM_BUDGET", prev_tela.c_str());
    else os::unset_env("TELA_RAM_BUDGET");
  }
};

std::vector<std::byte> make_pattern(std::size_t bytes, std::uint32_t seed) {
  std::vector<std::byte> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::byte>((i * 131u + seed * 17u + (i >> 8)) & 0xffu);
  }
  return out;
}

std::size_t count_open_fds() {
  std::error_code ec;
  if (!fs::is_directory("/proc/self/fd", ec)) return 0;
  std::size_t n = 0;
  for (const auto& entry : fs::directory_iterator("/proc/self/fd", ec)) {
    (void)entry;
    ++n;
  }
  return n;
}

void test_alignment_and_lifecycle() {
  const fs::path root = check::scratch("spill_lifecycle_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  fs::path session_dir;
  {
    auto session = std::make_shared<tela::SpillSession>(root, 4096);
    session_dir = session->dir();
    require(fs::is_directory(session_dir), "session dir created");

    const std::vector<std::byte> payload = make_pattern(13579, 7);
    const tela::SpillRange r = session->write_host(payload.data(), payload.size());
    require(r.file != nullptr, "write_host returns MappedFile");
    require(r.file_offset % tela::SpillSession::k_align_bytes == 0, "file_offset 4096B aligned");
    require(r.file->size() % tela::SpillSession::k_align_bytes == 0, "spill file size 4096B aligned");
    require(r.bytes == payload.size(), "logical byte size preserved");
    require(std::memcmp(r.file->data() + r.file_offset, payload.data(), payload.size()) == 0, "payload bytes match");
    require(session->written_bytes() == payload.size(), "written_bytes tracks logical bytes");

    std::vector<std::byte> direct_out(payload.size());
    tela::PinnedUploader loader("spill_read_test", std::size_t(1) << 20, 2);
    loader.read_host(direct_out.data(), r.source());
    require(std::memcmp(direct_out.data(), payload.data(), payload.size()) == 0, "PinnedUploader read_host matches");
  }
  require(!fs::exists(session_dir), "normal teardown removes session dir and files");

  fs::path unwind_dir;
  bool caught = false;
  try {
    tela::SpillSession session(root);
    unwind_dir = session.dir();
    const std::vector<std::byte> payload = make_pattern(8192, 19);
    const tela::SpillRange r = session.write_host(payload.data(), payload.size());
    require(r.file != nullptr, "unwind spill created");
    throw std::runtime_error("simulated unwind");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "exception propagated");
  require(!fs::exists(unwind_dir), "exception unwind removes session dir");

  fs::remove_all(root, ec);
}

void test_o_direct_bypasses_page_cache() {
  RamBudgetGuard guard;
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  const fs::path root = check::disk_scratch("spill_odirect_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  {
    tela::SpillSession session(root, std::size_t(4) << 20);
    const std::vector<std::byte> payload = make_pattern(std::size_t(2) << 20, 41);
    const tela::SpillRange r = session.write_host(payload.data(), payload.size());
    require(r.file != nullptr, "direct write_host returns MappedFile");
    const bool cached_after_write = r.file->is_cached(r.file_offset, r.bytes);

    std::vector<std::byte> out(payload.size());
    tela::PinnedUploader loader("spill_odirect_read", std::size_t(1) << 20, 2);
    loader.read_host(out.data(), r.source());
    require(std::memcmp(out.data(), payload.data(), payload.size()) == 0, "O_DIRECT read matches payload");
    if (r.file->direct_align_bytes() > 0) {
      require(!cached_after_write, "O_DIRECT write leaves page cache cold");
      require(!r.file->is_cached(r.file_offset, r.bytes), "O_DIRECT read_host leaves page cache cold");
    }
  }
  fs::remove_all(root, ec);
}

void test_decommit_and_close_before_unlink() {
  const fs::path root = check::scratch("spill_heap_borrow_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  constexpr std::size_t k_span = std::size_t(2) << 20;
  fs::path session_dir;
  std::weak_ptr<const os::MappedFile> wp_a;
  std::weak_ptr<const os::MappedFile> wp_b;
  {
    auto session = std::make_shared<tela::SpillSession>(root);
    session_dir = session->dir();

    auto shadow = tela::Pinned::reserved(2 * k_span);
    shadow->commit(0, 2 * k_span);
    std::memset(shadow->data(), 0x5a, 2 * k_span);
    const os::HostRangeResidency before = os::host_range_residency(shadow->data(), 2 * k_span);
    require(before.resident_bytes > 0, "touched shadow buffer is resident before decommit");
    shadow->decommit(0, 2 * k_span);
    const os::HostRangeResidency after = os::host_range_residency(shadow->data(), 2 * k_span);
    require(after.resident_bytes < before.resident_bytes, "decommit releases shadow host pages");

    tela::Heap heap;
    heap.set_spill_session(session);
    heap.reserve_host(2 * k_span);

    const std::vector<std::byte> a = make_pattern(k_span, 11);
    const std::vector<std::byte> b = make_pattern(k_span, 23);
    tela::SpillRange ra = session->write_host(a.data(), a.size());
    tela::SpillRange rb = session->write_host(b.data(), b.size());
    wp_a = ra.file;
    wp_b = rb.file;

    heap.borrow_range(k_span, k_span, rb.file, rb.file_offset);
    heap.borrow_range(0, k_span, ra.file, ra.file_offset);
    const long refs_while_borrowed = ra.file.use_count();

    require(heap.borrowed_bytes() == 2 * k_span, "borrowed_bytes equals sum of sorted spans");
    require(!check::error_of([&] { heap.borrow_range(k_span / 2, 4096, ra.file, 0); }).empty(),
            "overlapping borrow_range throws");
    require(!check::error_of([&] { heap.borrow_range(2 * k_span, 4096, ra.file, 0); }).empty(),
            "out-of-bounds borrow_range throws");
    require(heap.borrowed_bytes() == 2 * k_span, "failed borrow_range preserves borrowed_");

    heap.reset();
    require(heap.borrowed_bytes() == 0, "reset clears borrowed spans");
    require(heap.spill_session() == nullptr, "reset releases heap spill session");
    require(ra.file.use_count() < refs_while_borrowed, "reset drops Heap MappedFile ref while session alive");
    ra = {};
    rb = {};
    require(!wp_a.expired() && !wp_b.expired(), "session still owns shard mappings before teardown");
    session.reset();
  }
  require(wp_a.expired() && wp_b.expired(), "MappedFiles expired before SpillSession unlinked");
  require(!fs::exists(session_dir), "Heap destruction closed MappedFiles before SpillSession unlinked");
  fs::remove_all(root, ec);
}

std::uint64_t allocated_disk_bytes(const fs::path& path) {
#ifdef _WIN32
  DWORD hi = 0;
  const DWORD lo = GetCompressedFileSizeW(path.c_str(), &hi);
  if (lo == INVALID_FILE_SIZE && GetLastError() != NO_ERROR) return 0;
  return (static_cast<std::uint64_t>(hi) << 32) | lo;
#elif defined(__linux__)
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return 0;
  return static_cast<std::uint64_t>(st.st_blocks) * 512u;
#else
  (void)path;
  return 0;
#endif
}

void test_shard_preallocation_is_sparse() {
  RamBudgetGuard guard;
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  const fs::path root = check::disk_scratch("spill_sparse_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  {
    tela::SpillSession session(root);
    const std::vector<std::byte> payload = make_pattern(8192, 77);
    const tela::SpillRange r = session.write_host(payload.data(), payload.size());
    require(r.file != nullptr, "sparse spill write returns MappedFile");
    const fs::path shard = session.dir() / "shard_0.spill";
    require(fs::exists(shard), "shard file exists");
    const std::uint64_t logical = fs::file_size(shard, ec);
    require(logical >= tela::SpillSession::k_min_shard_bytes, "shard keeps its logical capacity");
    const std::uint64_t allocated = allocated_disk_bytes(shard);
    if (allocated > 0)
      require(allocated < logical / 4, "sparse preallocated shard allocates far less than its logical size");
  }
  fs::remove_all(root, ec);
}

void test_lazy_zero_spill_when_all_borrowed() {
  RamBudgetGuard guard;
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  const fs::path root = check::scratch("spill_lazy_zero_root");
  const fs::path src_path = check::scratch("spill_lazy_zero_src.bin");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::remove(src_path, ec);
  fs::create_directories(root, ec);

  constexpr std::size_t k_chunk = 16384;
  constexpr std::size_t k_total = 3 * k_chunk;
  const std::vector<std::byte> src_bytes = make_pattern(k_total, 137);
  {
    std::FILE* fp = os::open_file_write(src_path);
    require(fp != nullptr, "open lazy-zero source file");
    require(std::fwrite(src_bytes.data(), 1, src_bytes.size(), fp) == src_bytes.size(), "write lazy-zero source");
    std::fclose(fp);
  }

  auto src_file = std::make_shared<os::MappedFile>(src_path);
  tela::Heap heap;
  heap.set_spill_dir(root);
  heap.reserve_host(k_total);
  heap.borrow_range(2 * k_chunk, k_chunk, src_file, 2 * k_chunk);
  heap.borrow_range(0, k_chunk, src_file, 0);
  heap.borrow_range(k_chunk, k_chunk, src_file, k_chunk);

  require(heap.borrowed_bytes() == k_total, "all weight ranges borrowed");
  require(heap.spill_bytes() == 0, "zero spill_bytes when all ranges borrowed");
  require(heap.spill_session() == nullptr, "no spill session opened on borrow");

  std::byte dummy{};
  heap.spill_device_range(0, 0, &dummy, nullptr);
  heap.spill_device_range(0, k_total, &dummy, nullptr);
  heap.spill_device_range(k_chunk, k_chunk, &dummy, nullptr);

  require(heap.spill_session() == nullptr, "spill_device_range opens zero sessions when all bytes borrowed");
  require(heap.spill_bytes() == 0, "spill_bytes stays zero after fully-borrowed spill_device_range");
  require(heap.borrowed_bytes() == k_total, "borrowed_bytes unchanged");

  std::size_t entries = 0;
  for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
    (void)entry;
    ++entries;
  }
  require(entries == 0, "zero spill dirs or shards created when zero bytes spill");

  require(!check::error_of([&] { heap.spill_device_range(0, 4096, nullptr, nullptr); }).empty(),
          "null src_dev still throws");
  require(!check::error_of([&] { heap.spill_device_range(k_total, 4096, &dummy, nullptr); }).empty(),
          "out-of-range spill_device_range still throws");

  heap.reset();
  src_file.reset();
  fs::remove_all(root, ec);
  fs::remove(src_path, ec);
}

void test_non_sparse_fallback_and_bounds() {
  const fs::path root = check::scratch("spill_non_sparse_root");
  const fs::path dw_path = check::scratch("spill_non_sparse_dw.bin");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::remove(dw_path, ec);

  {
    constexpr std::size_t k_cap = 8192;
    os::DirectWriter writer(dw_path, k_cap, false);
    require(!writer.is_sparse(), "DirectWriter(allow_sparse=false) reports non-sparse");
    require(fs::file_size(dw_path, ec) == k_cap, "non-sparse DirectWriter sizes file to exact capacity");

    const std::vector<std::byte> a = make_pattern(4096, 51);
    const std::vector<std::byte> b = make_pattern(1234, 52);
    writer.write_at(0, a.data(), a.size());
    writer.write_at(4096, b.data(), b.size());
    writer.flush_range(0, k_cap);

    const std::vector<std::byte> over = make_pattern(4097, 53);
    require(!check::error_of([&] { writer.write_at(4096, over.data(), over.size()); }).empty(),
            "DirectWriter rejects aligned overflow past capacity");
    require(!check::error_of([&] { writer.write_at(k_cap, a.data(), a.size()); }).empty(),
            "DirectWriter rejects write at capacity");
    require(!check::error_of([&] { writer.write_at(128, a.data(), a.size()); }).empty(),
            "DirectWriter rejects unaligned offset");
    require(!check::error_of([&] { writer.write_at(0, nullptr, 4096); }).empty(),
            "DirectWriter rejects null source");
    require(!check::error_of([&] { writer.write_at(0, a.data(), std::numeric_limits<std::size_t>::max()); }).empty(),
            "DirectWriter rejects SIZE_MAX overflow");
    require(fs::file_size(dw_path, ec) == k_cap, "rejected writes never grow file beyond capacity");

    os::MappedFile mf(dw_path);
    require(mf.size() == k_cap, "mapped non-sparse file matches exact capacity");
    require(std::memcmp(mf.data(), a.data(), a.size()) == 0, "first non-sparse chunk matches");
    require(std::memcmp(mf.data() + 4096, b.data(), b.size()) == 0, "second non-sparse chunk matches");
  }
  fs::remove(dw_path, ec);

  {
    tela::SpillSession session(root, 0, false);
    const std::vector<std::size_t> sizes = {13579, 5000, 200000};
    const std::vector<std::size_t> aligned = {16384, 8192, 200704};
    std::vector<std::vector<std::byte>> payloads;
    std::vector<tela::SpillRange> ranges;
    std::size_t total_logical = 0;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      payloads.push_back(make_pattern(sizes[i], static_cast<std::uint32_t>(60 + i)));
      ranges.push_back(session.write_host(payloads.back().data(), payloads.back().size()));
      total_logical += sizes[i];
      const fs::path shard = session.dir() / ("shard_" + std::to_string(i) + ".spill");
      require(fs::exists(shard), "non-sparse fallback creates exact-sized shard");
      require(fs::file_size(shard, ec) == aligned[i], "non-sparse fallback caps shard at exact aligned size");
    }
    require(session.written_bytes() == total_logical, "non-sparse written_bytes tracks logical sum");

    tela::PinnedUploader loader("non_sparse_read", std::size_t(1) << 20, 2);
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      require(ranges[i].file_offset == 0 && ranges[i].bytes == sizes[i], "non-sparse range metadata");
      require(std::memcmp(ranges[i].file->data(), payloads[i].data(), sizes[i]) == 0, "mmap readback matches");
      std::vector<std::byte> got(sizes[i]);
      loader.read_host(got.data(), ranges[i].source());
      require(std::memcmp(got.data(), payloads[i].data(), sizes[i]) == 0, "PinnedUploader readback matches");
    }
  }
  fs::remove_all(root, ec);
}

void test_sparse_hole_write_read_integrity() {
  RamBudgetGuard guard;
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  const fs::path root = check::disk_scratch("spill_holes_root");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);

  tela::PinnedUploader loader("sparse_holes_read", std::size_t(1) << 20, 2);

  {
    constexpr std::size_t k_cap = std::size_t(64) << 20;
    const fs::path hole_file = root / "holes.spill";
    os::DirectWriter writer(hole_file, k_cap, true);
    auto mf = std::make_shared<os::MappedFile>(hole_file);

    struct Chunk {
      std::size_t offset;
      std::vector<std::byte> data;
    };
    const std::vector<Chunk> chunks = {
        {0, make_pattern(13579, 81)},
        {std::size_t(4) << 20, make_pattern(16384, 82)},
        {std::size_t(16) << 20, make_pattern(65537, 83)},
        {k_cap - 8192, make_pattern(8192, 84)},
    };
    for (const Chunk& c : chunks) {
      writer.write_at(c.offset, c.data.data(), c.data.size());
      writer.flush_range(c.offset, (c.data.size() + 4095) & ~std::size_t(4095));
    }

    for (const Chunk& c : chunks) {
      require(std::memcmp(mf->data() + c.offset, c.data.data(), c.data.size()) == 0,
              "mmap readback across sparse holes matches");
      std::vector<std::byte> got(c.data.size());
      const tela::ByteSource src{mf->data() + c.offset, c.data.size(), mf.get(), c.offset};
      loader.read_host(got.data(), src);
      require(std::memcmp(got.data(), c.data.data(), c.data.size()) == 0,
              "PinnedUploader readback across sparse holes matches");
    }

    const std::vector<std::pair<std::size_t, std::size_t>> holes = {
        {16384, 32768},
        {(std::size_t(4) << 20) + 16384, 65536},
        {(std::size_t(16) << 20) + 131072, 65536},
        {k_cap - 65536, 40960},
    };
    for (const auto& [off, len] : holes) {
      const bool mmap_zero = std::all_of(mf->data() + off, mf->data() + off + len,
                                         [](std::byte b) { return b == std::byte{0}; });
      require(mmap_zero, "unwritten sparse hole reads back as zeros via mmap");
      std::vector<std::byte> got(len, std::byte{0xff});
      const tela::ByteSource src{mf->data() + off, len, mf.get(), off};
      loader.read_host(got.data(), src);
      const bool read_zero = std::all_of(got.begin(), got.end(), [](std::byte b) { return b == std::byte{0}; });
      require(read_zero, "unwritten sparse hole reads back as zeros via PinnedUploader");
    }

    const std::uint64_t allocated = allocated_disk_bytes(hole_file);
    if (allocated > 0) require(allocated < k_cap / 4, "sparse holes keep disk allocation far below logical size");
  }

  {
    tela::SpillSession session(root);
    const std::vector<std::size_t> sizes = {13, 4095, 4096, 4097, 131073};
    std::vector<std::vector<std::byte>> payloads;
    std::vector<tela::SpillRange> ranges;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      payloads.push_back(make_pattern(sizes[i], static_cast<std::uint32_t>(90 + i)));
      ranges.push_back(session.write_host(payloads.back().data(), payloads.back().size()));
    }
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      require(std::memcmp(ranges[i].file->data() + ranges[i].file_offset, payloads[i].data(), sizes[i]) == 0,
              "sharded unaligned chunk mmap readback matches");
      std::vector<std::byte> got(sizes[i]);
      loader.read_host(got.data(), ranges[i].source());
      require(std::memcmp(got.data(), payloads[i].data(), sizes[i]) == 0,
              "sharded unaligned chunk PinnedUploader readback matches");
    }
  }
  fs::remove_all(root, ec);
}

void test_mid_write_failure_and_boundaries() {
  const fs::path root = check::scratch("spill_bounds_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  tela::SpillSession session(root);
  const std::vector<std::byte> payload = make_pattern(4096, 3);
  const tela::SpillRange zhost = session.write_host(payload.data(), 0);
  require(zhost.file == nullptr && zhost.bytes == 0, "write_host zero bytes returns empty range");
  require(!check::error_of([&] { (void)session.write_host(nullptr, 4096); }).empty(),
          "write_host null ptr throws");
  require(!check::error_of([&] {
            (void)session.write_host(payload.data(), std::numeric_limits<std::size_t>::max());
          }).empty(),
          "write_host SIZE_MAX overflows checked_align_up");
  tela::PinnedUploader dummy_up("bounds", std::size_t(1) << 20, 1);
  const tela::SpillRange zdev = tela::write_device(session, payload.data(), 0, nullptr, dummy_up);
  require(zdev.file == nullptr && zdev.bytes == 0, "write_device zero bytes returns empty range");
  require(!check::error_of([&] { (void)tela::write_device(session, nullptr, 4096, nullptr, dummy_up); }).empty(),
          "write_device null ptr throws");

  const tela::SpillRange ok = session.write_host(payload.data(), payload.size());
  require(ok.file != nullptr, "valid write_host succeeds before close");

  tela::Heap heap;
  heap.reserve_host(8192);
  require(!check::error_of([&] { heap.borrow_range(0, 0, ok.file, 0); }).empty(), "borrow zero throws");
  require(!check::error_of([&] { heap.borrow_range(0, 4096, nullptr, 0); }).empty(), "borrow null file throws");
  require(!check::error_of([&] { heap.borrow_range(0, 4096, ok.file, ok.file->size()); }).empty(),
          "borrow past file EOF throws");
  require(heap.borrowed_bytes() == 0, "rejected borrow_range leaves borrowed_ empty");

  session.unlink_all();
  require(!check::error_of([&] { (void)session.write_host(payload.data(), payload.size()); }).empty(),
          "write_host on closed session throws");
  fs::remove_all(root, ec);
}

void test_spill_fd_budget_bound() {
  const fs::path root = check::scratch("spill_fd_bound_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  const std::size_t fds_before = count_open_fds();
  constexpr std::size_t k_spans = 600;
  constexpr std::size_t k_span_bytes = 16384;
  {
    tela::SpillSession session(root);
    std::vector<tela::SpillRange> ranges;
    ranges.reserve(k_spans);
    for (std::size_t i = 0; i < k_spans; ++i) {
      const std::vector<std::byte> pat = make_pattern(k_span_bytes, static_cast<std::uint32_t>(i + 1));
      ranges.push_back(session.write_host(pat.data(), pat.size()));
    }
    require(session.written_bytes() == k_spans * k_span_bytes, "written_bytes sums all 600 spans");
    const std::size_t fds_during = count_open_fds();
    if (fds_before > 0) {
      require(fds_during <= fds_before + 16, "sharded spill session keeps open FD delta <= 16 across 600 spans");
    }
    for (std::size_t idx : {std::size_t(0), std::size_t(299), std::size_t(599)}) {
      const std::vector<std::byte> want = make_pattern(k_span_bytes, static_cast<std::uint32_t>(idx + 1));
      require(std::memcmp(ranges[idx].file->data() + ranges[idx].file_offset, want.data(), want.size()) == 0,
              "spot-checked sharded span matches");
    }
  }
  fs::remove_all(root, ec);
}

void test_failfast_and_stale_sweep() {
  const fs::path root = check::scratch("spill_sweep_root");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);

  const std::string space_err = check::error_of([&] {
    tela::SpillSession bad(root, std::numeric_limits<std::size_t>::max());
  });
  require(space_err.find("--spill-dir") != std::string::npos, "insufficient free space names --spill-dir");

  const fs::path file_as_dir = check::scratch("spill_file_not_dir");
  {
    std::FILE* fp = os::open_file_write(file_as_dir);
    require(fp != nullptr, "create blocker file");
    std::fclose(fp);
  }
  require(!check::error_of([&] { tela::SpillSession bad(file_as_dir); }).empty(), "unwritable spill_root fails fast");
  fs::remove(file_as_dir, ec);

  const fs::path dead_dir = root / "run_999999999_stale";
  const fs::path live_dir = root / ("run_" + std::to_string(os::process_id()) + "_live");
  fs::create_directories(dead_dir, ec);
  fs::create_directories(live_dir, ec);
  {
    std::FILE* fp = os::open_file_write(dead_dir / "0_old.spill");
    require(fp != nullptr, "write stale marker");
    std::fclose(fp);
  }

  tela::SpillSession::sweep_stale(root);
  require(!fs::exists(dead_dir), "sweep_stale removes dead PID dir");
  require(fs::exists(live_dir), "sweep_stale spares live self PID dir");

  fs::remove_all(root, ec);
}

void test_ram_budget_tri_state_and_tela_env() {
  RamBudgetGuard guard;
  os::unset_env("TELA_RAM_BUDGET");
  os::clear_host_ram_budget_bytes();
  const os::HostMemInfo real_mem = os::host_mem_info();
  require(real_mem.total_bytes > 0, "real host_mem_info total > 0");

  os::set_env("TELA_RAM_BUDGET", "8gb");
  require(os::host_ram_env_bytes() == (std::size_t(8) << 30), "TELA_RAM_BUDGET parsed by host_ram_env_bytes");
  require(os::host_mem_info().total_bytes == real_mem.total_bytes, "TELA_RAM_BUDGET preserves physical total_bytes");
  require(os::host_capacity().budget_cap_bytes == (std::size_t(8) << 30), "TELA_RAM_BUDGET sets budget_cap_bytes");
  require(os::host_mem_info().available_bytes <= (std::size_t(8) << 30), "TELA_RAM_BUDGET caps available_bytes");
  require(os::prefers_nvme_spill(std::size_t(8) << 30), "TELA_RAM_BUDGET=8gb spills 8 GiB need");

  os::set_env("TELA_RAM_BUDGET", "auto");
  require(os::host_ram_env_bytes() == 0, "TELA_RAM_BUDGET=auto yields 0");
  os::set_env("TELA_RAM_BUDGET", "8gb");

  os::set_host_ram_budget_bytes(0);
  require(os::host_capacity().budget_cap_bytes == 0 && os::host_mem_info().total_bytes == real_mem.total_bytes,
          "explicit --ram-budget auto (0) overrides TELA_RAM_BUDGET env");

  if (real_mem.effective_available_bytes() > (std::size_t(12) << 30)) {
    os::set_host_ram_budget_bytes(std::size_t(64) << 30);
    require(!os::prefers_nvme_spill(std::size_t(4) << 30), "64 GiB ram-budget keeps 4 GiB need in RAM");
    require(!os::MappedFile::prefers_file_backed_tail(std::size_t(4) << 30),
            "64 GiB ram-budget keeps the 4 GiB tail in RAM on every host");
  }

  os::set_host_ram_budget_bytes(std::size_t(16) << 30);
  require(os::host_ram_budget_bytes() == (std::size_t(16) << 30), "set_host_ram_budget_bytes updates getter");
  require(os::host_capacity().budget_cap_bytes == (std::size_t(16) << 30), "host_capacity honors 16 GiB cap");
  require(os::prefers_nvme_spill(std::size_t(15) << 30), "prefers_nvme_spill true for 15 GiB under 16 GiB cap");
  require(os::MappedFile::prefers_file_backed_tail(std::size_t(15) << 30),
          "prefers_file_backed_tail true for 15 GiB under 16 GiB cap");

  os::unset_env("TELA_RAM_BUDGET");
  require(os::host_ram_env_bytes() == 0, "host_ram_env_bytes never reads runtime g_host_ram_budget_bytes");

  os::set_env("TELA_RAM_BUDGET", "8gb");
  os::clear_host_ram_budget_bytes();
  require(os::host_capacity().budget_cap_bytes == (std::size_t(8) << 30),
          "clear_host_ram_budget_bytes restores TELA_RAM_BUDGET fallback");

  os::unset_env("TELA_RAM_BUDGET");
  require(os::prefers_nvme_spill(real_mem.total_bytes),
          "prefers_nvme_spill(need_bytes) true when need exceeds available headroom");
}

void test_layer_table_uniform_and_variable() {
  RamBudgetGuard guard;
  const fs::path root = check::scratch("layer_table_roundtrip");
  std::error_code ec;
  fs::remove_all(root, ec);

  tela::PinnedUploader loader("layer_table_test", std::size_t(1) << 20, 2);

  for (bool spill : {false, true}) {
    os::set_host_ram_budget_bytes(spill ? os::process_private_rss_bytes() : (std::size_t(64) << 30));
    constexpr std::size_t k_layer_bytes = 5120;
    constexpr int k_layers = 4;
    require(tela::LayerTable::ram_bytes(k_layer_bytes, k_layers) ==
                (spill ? k_layer_bytes : k_layer_bytes * std::size_t(k_layers)),
            "ram_bytes matches spill policy");
    require(tela::LayerTable::ram_bytes(300, 4) == (spill ? std::size_t(300) : std::size_t(2048)),
            "ram_bytes aligns RAM mode to k_align_bytes");
    require(tela::LayerTable::ram_bytes(k_layer_bytes, 0) == 0 && tela::LayerTable::ram_bytes(0, 4) == 0,
            "ram_bytes rejects zero");

    {
      tela::LayerTable table = tela::LayerTable::open(k_layer_bytes, k_layers, root);
      require(static_cast<bool>(table), "uniform table active");
      require(table.spilled() == spill, "uniform table mode matches budget");
      require(table.count() == k_layers && table.slot_bytes() == k_layer_bytes, "uniform metadata");
      require(table.total_bytes() == k_layer_bytes * std::size_t(k_layers), "uniform total_bytes");
      require((table.ram() != nullptr) == !spill, "uniform ram() accessor");

      std::vector<std::vector<std::byte>> expected;
      for (int l = 0; l < k_layers; ++l) {
        expected.push_back(make_pattern(k_layer_bytes, static_cast<std::uint32_t>(100 + l)));
        std::byte* dst = table.stage(l);
        if (!spill) {
          require(reinterpret_cast<std::uintptr_t>(dst) % tela::LayerTable::k_align_bytes == 0,
                  "RAM stage slice is 256B-aligned");
        } else {
          require(table.stage_bytes() >= k_layer_bytes, "spill stage buffer allocated before final commit");
          require(std::all_of(dst, dst + k_layer_bytes, [](std::byte b) { return b == std::byte{0}; }),
                  "spill stage buffer zero-filled");
        }
        std::memcpy(dst, expected[static_cast<std::size_t>(l)].data(), k_layer_bytes);
        table.commit(l);
      }
      require(!spill || table.stage_bytes() == 0, "spill stage buffer auto-freed after final commit");

      for (int l = 0; l < k_layers; ++l) {
        const tela::ByteSource src = table.source(l);
        require(src.bytes == k_layer_bytes && (src.file != nullptr) == spill, "source metadata matches mode");
        std::vector<std::byte> got(k_layer_bytes);
        loader.read_host(got.data(), src);
        require(std::memcmp(got.data(), expected[static_cast<std::size_t>(l)].data(), k_layer_bytes) == 0,
                "source round-trip bit-exact");
      }

      const tela::Pieces pieces = table.pieces(2);
      require(pieces.slot_bytes == k_layer_bytes && pieces.copies.size() == std::size_t(k_layers * 2),
              "pieces(passes=2) shape");
      for (int pass = 0; pass < 2; ++pass) {
        for (int l = 0; l < k_layers; ++l) {
          const tela::Copy& c = pieces.copies[static_cast<std::size_t>(pass * k_layers + l)][0];
          require(c.offset == 0 && c.bytes == k_layer_bytes && (c.file != nullptr) == spill, "copy metadata");
          require(std::memcmp(c.host, expected[static_cast<std::size_t>(l)].data(), k_layer_bytes) == 0,
                  "pieces(2) payload matches");
        }
      }
    }

    {
      const std::vector<std::size_t> sizes = {300, 4111, 8192, 1025};
      tela::LayerTable table = tela::LayerTable::open(sizes, root);
      require(table.spilled() == spill && table.count() == 4 && table.slot_bytes() == 8192, "variable metadata");
      std::vector<std::vector<std::byte>> expected;
      for (std::size_t i = 0; i < sizes.size(); ++i) {
        expected.push_back(make_pattern(sizes[i], static_cast<std::uint32_t>(200 + i)));
        if (i % 2 == 0) {
          table.commit(static_cast<int>(i), expected[i].data());
        } else {
          std::byte* dst = table.stage(static_cast<int>(i));
          std::memcpy(dst, expected[i].data(), sizes[i]);
          table.commit(static_cast<int>(i));
        }
      }
      require(!spill || table.stage_bytes() == 0, "variable spill stage auto-freed");
      const tela::Pieces pieces = table.pieces(2);
      require(pieces.slot_bytes == 8192 && pieces.copies.size() == 8, "variable pieces(2) shape");
      for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < sizes.size(); ++i) {
          const tela::Copy& c = pieces.copies[static_cast<std::size_t>(pass) * sizes.size() + i][0];
          require(c.bytes == sizes[i] && std::memcmp(c.host, expected[i].data(), sizes[i]) == 0,
                  "variable pieces(2) payload matches");
        }
      }
    }
  }
  fs::remove_all(root, ec);
}

void test_layer_table_unwind_boundaries_and_ring_guard() {
  RamBudgetGuard guard;
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  const fs::path root = check::scratch("layer_table_unwind");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);

  bool caught = false;
  try {
    tela::LayerTable table = tela::LayerTable::open(4096, 4, root);
    std::byte* dst = table.stage(0);
    dst[0] = std::byte{0x42};
    table.commit(0);
    throw std::runtime_error("cancel mid-pack");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "exception propagated from partial LayerTable pack");
  std::size_t leftovers = 0;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("run_")) ++leftovers;
  }
  require(leftovers == 0, "partial LayerTable unwind leaves zero run_* spill dirs");

  require(!check::error_of([&] { (void)tela::LayerTable::open(4096, 0, root); }).empty(), "count=0 rejected");
  require(!check::error_of([&] { (void)tela::LayerTable::open(4096, -1, root); }).empty(), "count<0 rejected");
  require(!check::error_of([&] { (void)tela::LayerTable::open(0, 2, root); }).empty(), "layer_bytes=0 rejected");
  require(!check::error_of([&] {
            std::vector<std::size_t> empty;
            (void)tela::LayerTable::open(empty, root);
          }).empty(),
          "empty span rejected");
  require(!check::error_of([&] {
            const std::vector<std::size_t> zero_mid = {4096, 0, 4096};
            (void)tela::LayerTable::open(zero_mid, root);
          }).empty(),
          "zero element in span rejected");
  require(!check::error_of([&] {
            const std::size_t half = (std::numeric_limits<std::size_t>::max() / 2) + 4096;
            const std::vector<std::size_t> big = {half, half};
            (void)tela::LayerTable::open(big, root);
          }).empty(),
          "64-bit total overflow rejected");

  {
    tela::LayerTable table = tela::LayerTable::open(4096, 2, root);
    require(!check::error_of([&] { (void)table.stage(-1); }).empty(), "stage(-1) rejected");
    require(!check::error_of([&] { (void)table.stage(2); }).empty(), "stage(count) rejected");
    require(!check::error_of([&] { table.commit(0); }).empty(), "commit without stage rejected in spill mode");
    require(!check::error_of([&] { table.commit(0, nullptr); }).empty(), "commit(null) rejected");
    require(!check::error_of([&] { (void)table.source(0); }).empty(), "uncommitted source rejected");
    require(!check::error_of([&] { (void)table.pieces(1); }).empty(), "uncommitted pieces rejected");

    const std::vector<std::byte> pat = make_pattern(4096, 99);
    table.commit(0, pat.data());
    table.commit(1, pat.data());
    const tela::Pieces spilled_pieces = table.pieces(1);
    const std::string ring_err = check::error_of([&] {
      tela::Ring bad_ring(spilled_pieces, 2, nullptr, nullptr, nullptr);
    });
    require(ring_err.find("file-backed copy") != std::string::npos,
            "Ring rejects file-backed Pieces when uploader is nullptr");

    tela::Pieces overflow_pieces;
    overflow_pieces.slot_bytes = 4096;
    overflow_pieces.copies = {{tela::Copy{pat.data(), std::numeric_limits<std::size_t>::max() - 16, 32, nullptr}}};
    require(!check::error_of([&] {
              tela::Ring bad_ring(overflow_pieces, 2, nullptr, nullptr, nullptr);
            }).empty(),
            "Ring rejects 64-bit offset+bytes overflow");
  }

  fs::remove_all(root, ec);
}

}

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--sweep-dir") == 0) {
    tela::SpillSession::sweep_stale(fs::path(argv[2]));
    return 0;
  }
  return check::run("spill_file_lifecycle_and_stale_sweep", [] {
    test_alignment_and_lifecycle();
    test_o_direct_bypasses_page_cache();
    test_decommit_and_close_before_unlink();
    test_shard_preallocation_is_sparse();
    test_lazy_zero_spill_when_all_borrowed();
    test_non_sparse_fallback_and_bounds();
    test_sparse_hole_write_read_integrity();
    test_mid_write_failure_and_boundaries();
    test_spill_fd_budget_bound();
    test_failfast_and_stale_sweep();
    test_ram_budget_tri_state_and_tela_env();
    test_layer_table_uniform_and_variable();
    test_layer_table_unwind_boundaries_and_ring_guard();
  });
}
