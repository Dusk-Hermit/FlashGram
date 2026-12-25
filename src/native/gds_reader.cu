// CPU-submitted cuFile backend; NOT GPU NVMe doorbells. Strict local-file V1.
#include <cuda_runtime.h>
#include <cufile.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
thread_local char error[1024];
std::atomic<bool> active{false};
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void cf(CUfileError_t e) { if (e.err != CU_FILE_SUCCESS) throw std::runtime_error("cuFile operation failed: " + std::to_string(e.err)); }
void require(bool b, const char* why) { if (!b) throw std::runtime_error(why); }
struct Gds {
  int fd = -1, gpu = 0; CUfileHandle_t file{};
  void* allocation = nullptr; unsigned char *pages = nullptr, *output = nullptr;
  uint32_t *plan = nullptr, *host_plan = nullptr;
  uint64_t blocks; bool busy = false, retired = false, borrowed = false, hazard = false;
  cudaEvent_t ready{}, consumed{}; cudaStream_t consumer{};
};
__global__ void gather(const unsigned char* pages, unsigned char* output, const uint32_t* plan, unsigned n) {
  unsigned row = blockIdx.x;
  if (row >= n) return;
  for (unsigned b = threadIdx.x; b < 1024; b += blockDim.x)
    output[row * 1024 + b] = pages[plan[2 * row] * 4096 + plan[2 * row + 1] * 1024 + b];
}
}
extern "C" const char* eg_gds_error() { return error; }
extern "C" void* eg_gds_open(const char* path, uint64_t blocks, int gpu) {
  Gds* g = nullptr;
  bool reserved = false, opened = false;
  try {
    require(std::getenv("CUFILE_ENV_PATH_JSON"), "project strict cuFile configuration must be set before loading backend");
    require(blocks && !(blocks % 4) && blocks <= INT64_MAX / 1024, "GDS V1 requires a 4KiB-aligned image length");
    bool expected = false;
    require(active.compare_exchange_strong(expected, true), "one GDS reader per isolated process is supported"); reserved = true;
    ck(cudaSetDevice(gpu)); cf(cuFileDriverOpen()); opened = true;
    CUfileDrvProps_t props{}; cf(cuFileDriverGetProperties(&props));
    require(!(props.nvfs.dcontrolflags & (1u << CU_FILE_ALLOW_COMPAT_MODE)), "cuFile compatibility fallback is enabled; refusing direct-path claim");
    require(props.nvfs.dstatusflags & (1u << CU_FILE_NVME_SUPPORTED), "NVMe GDS path unsupported; no POSIX fallback");
    g = new Gds; g->gpu = gpu; g->blocks = blocks;
    g->fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    struct stat st{}; struct statfs fs{};
    require(g->fd >= 0 && !fstat(g->fd, &st) && S_ISREG(st.st_mode) && st.st_size == static_cast<off_t>(blocks * 1024), "GDS requires an exact-size regular file");
    require(!fstatfs(g->fd, &fs) && (fs.f_type == 0xef53 || fs.f_type == 0x58465342), "GDS V1 only permits local ext4/XFS; other filesystems can force compatibility IO");
    CUfileDescr_t desc{}; desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD; desc.handle.fd = g->fd;
    cf(cuFileHandleRegister(&g->file, &desc));
    ck(cudaMalloc(&g->allocation, 32 * 4096 + 4096));
    g->pages = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(g->allocation) + 4095) & ~uintptr_t(4095));
    cf(cuFileBufRegister(g->pages, 32 * 4096, 0));
    ck(cudaMalloc(&g->output, 32 * 1024)); ck(cudaMalloc(&g->plan, 64 * sizeof(uint32_t)));
    ck(cudaMallocHost(&g->host_plan, 64 * sizeof(uint32_t)));
    ck(cudaEventCreateWithFlags(&g->ready, cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&g->consumed, cudaEventDisableTiming));
    return g;
  } catch (const std::exception& e) {
    // No IO has been submitted during open, so partial setup may be released.
    if (g) {
      if (g->pages) cuFileBufDeregister(g->pages);
      if (g->file) cuFileHandleDeregister(g->file);
      if (g->fd >= 0) close(g->fd);
      cudaFree(g->allocation); cudaFree(g->output); cudaFree(g->plan); cudaFreeHost(g->host_plan);
      if (g->ready) cudaEventDestroy(g->ready); if (g->consumed) cudaEventDestroy(g->consumed);
      delete g;
    }
    if (opened) cuFileDriverClose();
    if (reserved) active.store(false);
    std::snprintf(error, sizeof(error), "%s", e.what()); return nullptr;
  }
}
extern "C" int eg_gds_read(void* handle, const uint64_t* blocks, unsigned n, void* stream,
 void** output, uint64_t* physical_reads) {
  auto* g = static_cast<Gds*>(handle);
  bool scheduled = false;
  try {
    require(g && !g->hazard && n && n <= 32, "invalid GDS batch/binding"); ck(cudaSetDevice(g->gpu));
    require(!g->busy || (g->retired && cudaEventQuery(g->consumed) == cudaSuccess), "GDS lease still active");
    uint64_t pages[32]; unsigned count = 0;
    for (unsigned i = 0; i < n; ++i) {
      require(blocks[i] < g->blocks, "GDS block outside image");
      for (unsigned j = 0; j < i; ++j) require(blocks[i] != blocks[j], "duplicate GDS block");
      uint64_t page = blocks[i] / 4;
      unsigned group = 0; while (group < count && pages[group] != page) ++group;
      if (group == count) pages[count++] = page;
      g->host_plan[2 * i] = group; g->host_plan[2 * i + 1] = blocks[i] % 4;
    }
    // cuFileRead is synchronous on CPU here. Its submission is NOT GPU initiated.
    for (unsigned i = 0; i < count; ++i) {
      auto bytes = cuFileRead(g->file, g->pages, 4096, pages[i] * 4096, i * 4096);
      require(bytes == 4096, "cuFile short/error read; no READY published");
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    g->busy = true; g->retired = g->borrowed = false;
    scheduled = true;
    ck(cudaMemcpyAsync(g->plan, g->host_plan, n * 2 * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    gather<<<n, 256, 0, s>>>(g->pages, g->output, g->plan, n); ck(cudaGetLastError());
    ck(cudaEventRecord(g->ready, s)); *output = g->output; *physical_reads = count;
    return 0;
  } catch (const std::exception& e) {
    if (scheduled && g) g->hazard = true;
    std::snprintf(error, sizeof(error), "%s", e.what()); return -1;
  }
}
extern "C" int eg_gds_wait(void* handle, void* stream) {
  auto* g = static_cast<Gds*>(handle);
  try {
    require(g && !g->hazard && g->busy && !g->borrowed && !g->retired, "invalid GDS wait"); ck(cudaSetDevice(g->gpu));
    g->consumer = reinterpret_cast<cudaStream_t>(stream);
    ck(cudaStreamWaitEvent(g->consumer, g->ready, 0)); g->borrowed = true; return 0;
  } catch (const std::exception& e) { std::snprintf(error, sizeof(error), "%s", e.what()); return -1; }
}
extern "C" int eg_gds_release(void* handle, void* stream) {
  auto* g = static_cast<Gds*>(handle);
  try {
    require(g && !g->hazard && g->busy && g->borrowed && !g->retired && g->consumer == reinterpret_cast<cudaStream_t>(stream), "invalid GDS release");
    ck(cudaSetDevice(g->gpu)); ck(cudaEventRecord(g->consumed, g->consumer)); g->retired = true; return 0;
  } catch (const std::exception& e) { std::snprintf(error, sizeof(error), "%s", e.what()); return -1; }
}
extern "C" int eg_gds_close(void* handle) {
  auto* g = static_cast<Gds*>(handle);
  try {
    require(g && !g->hazard, "invalid/uncertain GDS binding"); ck(cudaSetDevice(g->gpu));
    require(!g->busy || (g->retired && cudaEventQuery(g->consumed) == cudaSuccess), "GDS lease still active");
    g->hazard = true;
    cf(cuFileBufDeregister(g->pages)); cuFileHandleDeregister(g->file);
    close(g->fd); cudaFree(g->allocation); cudaFree(g->output); cudaFree(g->plan); cudaFreeHost(g->host_plan);
    cudaEventDestroy(g->ready); cudaEventDestroy(g->consumed); cf(cuFileDriverClose()); delete g; active.store(false); return 0;
  } catch (const std::exception& e) { std::snprintf(error, sizeof(error), "%s", e.what()); return -1; }
}
