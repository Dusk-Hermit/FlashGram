// CUDA 12.6 green-context API, dynamically resolved for older-driver fail-closed.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
thread_local char resource_error[1024];
void rt(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
struct Green {
  int device = 0;
  void* library = nullptr;
  CUgreenCtx green{}; CUcontext context{}, original{};
  CUstream stream{};
#define GF(name) decltype(&name) name##_ = nullptr;
  GF(cuDeviceGet) GF(cuCtxGetCurrent) GF(cuCtxSetCurrent) GF(cuDeviceGetDevResource)
  GF(cuDevSmResourceSplitByCount) GF(cuDevResourceGenerateDesc) GF(cuGreenCtxCreate)
  GF(cuCtxFromGreenCtx) GF(cuGreenCtxStreamCreate) GF(cuGreenCtxDestroy)
  GF(cuStreamCreateWithPriority) GF(cuStreamGetGreenCtx)
  GF(cuStreamSynchronize) GF(cuStreamDestroy) GF(cuGetErrorString)
#undef GF
  void ck(CUresult rc) {
    if (rc == CUDA_SUCCESS) return;
    const char* text = nullptr;
    if (cuGetErrorString_) cuGetErrorString_(rc, &text);
    throw std::runtime_error("green context driver error " + std::to_string(int(rc)) + ": " + (text ? text : "unsupported"));
  }
  void load() {
    library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error("CUDA driver unavailable");
#define GL(name) name##_ = reinterpret_cast<decltype(name##_)>(dlsym(library, #name)); if (!name##_) throw std::runtime_error("green context API unsupported: " #name);
    GL(cuDeviceGet) GL(cuCtxGetCurrent) GL(cuCtxSetCurrent) GL(cuGetErrorString)
    GL(cuDeviceGetDevResource) GL(cuDevSmResourceSplitByCount) GL(cuDevResourceGenerateDesc)
    GL(cuGreenCtxCreate) GL(cuCtxFromGreenCtx) GL(cuGreenCtxDestroy)
    GL(cuStreamCreateWithPriority) GL(cuStreamGetGreenCtx)
    GL(cuStreamSynchronize)
#undef GL
    cuGreenCtxStreamCreate_ = reinterpret_cast<decltype(cuGreenCtxStreamCreate_)>(dlsym(library, "cuGreenCtxStreamCreate"));
    cuStreamDestroy_ = reinterpret_cast<decltype(cuStreamDestroy_)>(dlsym(library, "cuStreamDestroy_v2"));
    if (!cuStreamDestroy_) throw std::runtime_error("stream destroy API unavailable");
  }
};
__global__ void sm_probe(unsigned* output) {
  unsigned id; asm("mov.u32 %0, %%smid;" : "=r"(id));
  if (!threadIdx.x) output[blockIdx.x] = id;
}
}
extern "C" const char* eg_resource_error() { return resource_error; }
extern "C" void* eg_green_open(int device, unsigned requested_sms, void** stream,
                                  unsigned* assigned_sms) {
  auto* g = new Green;
  try {
    if (!requested_sms) throw std::runtime_error("SM request must be positive");
    g->device = device; rt(cudaSetDevice(device)); rt(cudaFree(nullptr)); g->load();
    g->ck(g->cuCtxGetCurrent_(&g->original));
    CUdevice dev; g->ck(g->cuDeviceGet_(&dev, device));
    CUdevResource input{}, partition{}, remaining{};
    g->ck(g->cuDeviceGetDevResource_(dev, &input, CU_DEV_RESOURCE_TYPE_SM));
    if (requested_sms > input.sm.smCount) throw std::runtime_error("SM request exceeds device");
    unsigned count = 1;
    g->ck(g->cuDevSmResourceSplitByCount_(&partition, &count, &input, &remaining, 0, requested_sms));
    if (count != 1) throw std::runtime_error("no valid green-context SM partition");
    CUdevResourceDesc descriptor{};
    g->ck(g->cuDevResourceGenerateDesc_(&descriptor, &partition, 1));
    g->ck(g->cuGreenCtxCreate_(&g->green, descriptor, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    g->ck(g->cuCtxFromGreenCtx_(&g->context, g->green));
    if (g->cuGreenCtxStreamCreate_) {
      g->ck(g->cuGreenCtxStreamCreate_(&g->stream, g->green, CU_STREAM_NON_BLOCKING, 0));
    } else {
      // Official CUDA 12.4 path: create on the converted green context. This
      // preserves the SM partition; it is NOT a full-device fallback stream.
      g->ck(g->cuCtxSetCurrent_(g->context));
      auto rc = g->cuStreamCreateWithPriority_(&g->stream, CU_STREAM_NON_BLOCKING, 0);
      g->ck(g->cuCtxSetCurrent_(g->original));
      g->ck(rc);
    }
    CUgreenCtx actual{}; g->ck(g->cuStreamGetGreenCtx_(g->stream, &actual));
    if (actual != g->green) throw std::runtime_error("stream is not bound to requested green context");
    *stream = g->stream; *assigned_sms = partition.sm.smCount;
    return g;
  } catch (const std::exception& e) {
    if (g->original && g->cuCtxSetCurrent_) g->cuCtxSetCurrent_(g->original);
    if (g->stream && g->cuStreamDestroy_) g->cuStreamDestroy_(g->stream);
    if (g->green && g->cuGreenCtxDestroy_) g->cuGreenCtxDestroy_(g->green);
    if (g->library) dlclose(g->library);
    delete g;
    std::snprintf(resource_error, sizeof(resource_error), "%s", e.what()); return nullptr;
  }
}
extern "C" int eg_green_probe(void* handle, unsigned* host_ids) {
  auto* g = static_cast<Green*>(handle);
  unsigned* device_ids = nullptr;
  CUcontext previous{};
  try {
    if (!g) throw std::runtime_error("closed green context");
    rt(cudaSetDevice(g->device));
    g->ck(g->cuCtxGetCurrent_(&previous));
    rt(cudaMalloc(&device_ids, 256*sizeof(unsigned)));
    g->ck(g->cuCtxSetCurrent_(g->context));
    sm_probe<<<256, 32, 0, reinterpret_cast<cudaStream_t>(g->stream)>>>(device_ids);
    rt(cudaGetLastError()); g->ck(g->cuStreamSynchronize_(g->stream));
    g->ck(g->cuCtxSetCurrent_(previous));
    rt(cudaMemcpy(host_ids, device_ids, 256*sizeof(unsigned), cudaMemcpyDeviceToHost));
    rt(cudaFree(device_ids)); return 0;
  } catch (const std::exception& e) {
    // Do not release memory unless the stream was proven idle.
    bool idle = g && g->cuStreamSynchronize_ && g->cuStreamSynchronize_(g->stream) == CUDA_SUCCESS;
    if (previous && g) g->cuCtxSetCurrent_(previous);
    if (idle && device_ids) cudaFree(device_ids);
    std::snprintf(resource_error, sizeof(resource_error), "%s", e.what()); return -1;
  }
}
extern "C" int eg_green_close(void* handle) {
  auto* g = static_cast<Green*>(handle);
  try {
    if (!g) return 0;
    g->ck(g->cuStreamSynchronize_(g->stream));
    g->ck(g->cuStreamDestroy_(g->stream));
    g->ck(g->cuGreenCtxDestroy_(g->green));
    dlclose(g->library); delete g; return 0;
  } catch (const std::exception& e) {
    std::snprintf(resource_error, sizeof(resource_error), "%s", e.what()); return -1;
  }
}
// Borrow the parent's resource domain; never create a second SM reservation.
extern "C" void* eg_stream_clone_open(void* parent,void** stream) {
  auto* g=new Green;
  try {
    if(!stream) throw std::runtime_error("null stream output");
    g->load(); g->ck(g->cuCtxGetCurrent_(&g->original));
    g->ck(g->cuStreamGetGreenCtx_(reinterpret_cast<CUstream>(parent),&g->green));
    if(g->green && g->cuGreenCtxStreamCreate_) {
      g->ck(g->cuGreenCtxStreamCreate_(&g->stream,g->green,CU_STREAM_NON_BLOCKING,0));
    } else {
      if(g->green) {
        g->ck(g->cuCtxFromGreenCtx_(&g->context,g->green));
        g->ck(g->cuCtxSetCurrent_(g->context));
      }
      auto rc=g->cuStreamCreateWithPriority_(&g->stream,CU_STREAM_NON_BLOCKING,0);
      g->ck(g->cuCtxSetCurrent_(g->original)); g->ck(rc);
    }
    CUgreenCtx actual{}; g->ck(g->cuStreamGetGreenCtx_(g->stream,&actual));
    if(actual!=g->green) throw std::runtime_error("stream clone changed resource domain");
    *stream=g->stream; return g;
  } catch(const std::exception& e) {
    if(g->original && g->cuCtxSetCurrent_) g->cuCtxSetCurrent_(g->original);
    if(g->stream && g->cuStreamDestroy_) g->cuStreamDestroy_(g->stream);
    if(g->library) dlclose(g->library); delete g;
    std::snprintf(resource_error,sizeof(resource_error),"%s",e.what()); return nullptr;
  }
}
extern "C" int eg_stream_clone_close(void* handle) {
  auto* g=static_cast<Green*>(handle);
  try {
    if(!g) return 0;
    g->ck(g->cuStreamSynchronize_(g->stream));
    g->ck(g->cuStreamDestroy_(g->stream));
    // The borrowed green context belongs to the original resource owner.
    dlclose(g->library); delete g; return 0;
  } catch(const std::exception& e) {
    std::snprintf(resource_error,sizeof(resource_error),"%s",e.what()); return -1;
  }
}
