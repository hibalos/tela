#include <cuda.h>
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace {

template <class T>
std::uint64_t to_u64(T value) noexcept {
  if constexpr (std::is_pointer_v<T>) {
    return reinterpret_cast<std::uintptr_t>(value);
  } else {
    return static_cast<std::uint64_t>(value);
  }
}

template <class... Args>
void record(const char* op, Args... args) noexcept {
  const int saved = errno;
  std::printf("trace %s", op);
  (std::printf(" %llu", static_cast<unsigned long long>(to_u64(args))), ...);
  std::printf("\n");
  std::fflush(stdout);
  errno = saved;
}

struct FileId {
  dev_t device = 0;
  ino_t inode = 0;

  explicit FileId(int fd) noexcept {
    struct stat info{};
    const int saved = errno;
    if (fd >= 0 && ::fstat(fd, &info) == 0) {
      device = info.st_dev;
      inode = info.st_ino;
    }
    errno = saved;
  }
};

template <auto Function>
decltype(Function) original = nullptr;

template <auto Function>
void* intercept(void* address, decltype(Function) callback) noexcept {
  original<Function> = reinterpret_cast<decltype(Function)>(address);
  return reinterpret_cast<void*>(callback);
}

}  // namespace

extern "C" {

decltype(dlsym) __real_dlsym;
decltype(mmap) __real_mmap;
decltype(munmap) __real_munmap;
decltype(ftruncate) __real_ftruncate;
decltype(pwrite) __real_pwrite;
cudaError_t __real_cudaMalloc(void**, std::size_t);
cudaError_t __real_cudaHostAlloc(void**, std::size_t, unsigned);
cudaError_t __real_cudaHostGetDevicePointer(void**, void*, unsigned);
decltype(cudaFree) __real_cudaFree;
decltype(cudaFreeHost) __real_cudaFreeHost;
decltype(cudaHostRegister) __real_cudaHostRegister;
decltype(cudaHostUnregister) __real_cudaHostUnregister;
decltype(cudaMemsetAsync) __real_cudaMemsetAsync;
cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
decltype(cudaStreamSynchronize) __real_cudaStreamSynchronize;
decltype(cudaDeviceSynchronize) __real_cudaDeviceSynchronize;

void* __wrap_dlsym(void* lib, const char* name) noexcept {
  void* address = __real_dlsym(lib, name);
  if (!address) return nullptr;
  if (std::strcmp(name, "cuMemGetAllocationGranularity") == 0) {
    return intercept<cuMemGetAllocationGranularity>(address, [](auto* out, auto* prop, auto flag) {
      const auto code = original<cuMemGetAllocationGranularity>(out, prop, flag);
      record("granule", code, code ? 0 : *out, prop->location.type, prop->location.id, flag);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemAddressReserve") == 0) {
    return intercept<cuMemAddressReserve>(address, [](auto* out, auto bytes, auto align, auto hint, auto flags) {
      const auto code = original<cuMemAddressReserve>(out, bytes, align, hint, flags);
      record("reserve", code, code ? 0 : *out, bytes, align, hint, flags);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemCreate") == 0) {
    return intercept<cuMemCreate>(address, [](auto* out, auto bytes, auto* prop, auto flags) {
      const auto code = original<cuMemCreate>(out, bytes, prop, flags);
      record("create", code, code ? 0 : *out, bytes, prop->type, prop->location.type, prop->location.id, flags);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemMap") == 0) {
    return intercept<cuMemMap>(address, [](auto ptr, auto bytes, auto offset, auto handle, auto flags) {
      const auto code = original<cuMemMap>(ptr, bytes, offset, handle, flags);
      record("map", code, ptr, bytes, offset, handle, flags);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemSetAccess") == 0) {
    return intercept<cuMemSetAccess>(address, [](auto ptr, auto bytes, auto* desc, auto count) {
      const auto code = original<cuMemSetAccess>(ptr, bytes, desc, count);
      record("access", code, ptr, bytes, count, count ? desc->location.type : CU_MEM_LOCATION_TYPE_INVALID,
             count ? desc->location.id : -1, count ? desc->flags : CU_MEM_ACCESS_FLAGS_PROT_NONE);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemUnmap") == 0) {
    return intercept<cuMemUnmap>(address, [](auto ptr, auto bytes) {
      const auto code = original<cuMemUnmap>(ptr, bytes);
      record("unmap", code, ptr, bytes);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemRelease") == 0) {
    return intercept<cuMemRelease>(address, [](auto handle) {
      const auto code = original<cuMemRelease>(handle);
      record("release", code, handle);
      return code;
    });
  }
  if (std::strcmp(name, "cuMemAddressFree") == 0) {
    return intercept<cuMemAddressFree>(address, [](auto ptr, auto bytes) {
      const auto code = original<cuMemAddressFree>(ptr, bytes);
      record("unreserve", code, ptr, bytes);
      return code;
    });
  }
  return address;
}

void* __wrap_mmap(void* ptr, std::size_t bytes, int prot, int flags, int fd, off_t offset) {
  void* out = __real_mmap(ptr, bytes, prot, flags, fd, offset);
  const FileId file(fd);
  record("mmap", out == MAP_FAILED, out, bytes, offset, file.device, file.inode);
  return out;
}

int __wrap_munmap(void* ptr, std::size_t bytes) {
  const int code = __real_munmap(ptr, bytes);
  record("munmap", code, ptr, bytes);
  return code;
}

int __wrap_ftruncate(int fd, off_t bytes) {
  const int code = __real_ftruncate(fd, bytes);
  const FileId file(fd);
  record("truncate", code, file.device, file.inode, bytes);
  return code;
}

ssize_t __wrap_pwrite(int fd, const void* src, std::size_t bytes, off_t offset) {
  const auto count = __real_pwrite(fd, src, bytes, offset);
  const FileId file(fd);
  record("write", count != static_cast<ssize_t>(bytes), file.device, file.inode, offset, src, bytes, count);
  return count;
}

cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
  const auto code = __real_cudaMalloc(ptr, bytes);
  record("malloc", code, code ? nullptr : *ptr, bytes);
  return code;
}

cudaError_t __wrap_cudaFree(void* ptr) {
  const auto code = __real_cudaFree(ptr);
  record("free", code, ptr);
  return code;
}

cudaError_t __wrap_cudaHostAlloc(void** ptr, std::size_t bytes, unsigned flags) {
  const auto code = __real_cudaHostAlloc(ptr, bytes, flags);
  record("host", code, code ? nullptr : *ptr, bytes, flags);
  return code;
}

cudaError_t __wrap_cudaFreeHost(void* ptr) {
  const auto code = __real_cudaFreeHost(ptr);
  record("unhost", code, ptr);
  return code;
}

cudaError_t __wrap_cudaHostRegister(void* ptr, std::size_t bytes, unsigned flags) {
  const auto code = __real_cudaHostRegister(ptr, bytes, flags);
  record("pin", code, ptr, bytes, flags);
  return code;
}

cudaError_t __wrap_cudaHostUnregister(void* ptr) {
  const auto code = __real_cudaHostUnregister(ptr);
  record("unpin", code, ptr);
  return code;
}

cudaError_t __wrap_cudaHostGetDevicePointer(void** out, void* ptr, unsigned flags) {
  const auto code = __real_cudaHostGetDevicePointer(out, ptr, flags);
  record("alias", code, code ? nullptr : *out, ptr, flags);
  return code;
}

cudaError_t __wrap_cudaMemsetAsync(void* dst, int value, std::size_t bytes, cudaStream_t stream) {
  const auto code = __real_cudaMemsetAsync(dst, value, bytes, stream);
  record("fill", code, dst, value, bytes, stream);
  return code;
}

cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t stream) {
  const auto code = __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
  record("copy", code, dst, src, bytes, kind, stream);
  return code;
}

cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
  const auto code = __real_cudaStreamSynchronize(stream);
  record("fence", code, stream);
  return code;
}

cudaError_t __wrap_cudaDeviceSynchronize() {
  const auto code = __real_cudaDeviceSynchronize();
  record("drain", code);
  return code;
}

}  // extern "C"
