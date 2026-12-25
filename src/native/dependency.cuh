#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

namespace engram {
inline void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Alternative device-signal policies must implement this boundary and establish
// the same payload visibility. A flag store alone is not a peer-DMA completion.
class StreamDependency {
 public:
  virtual ~StreamDependency() = default;
  virtual void record(cudaStream_t producer) = 0;
  virtual void wait(cudaStream_t consumer) = 0;
};

class CudaEventDependency final : public StreamDependency {
  cudaEvent_t event_{};
 public:
  CudaEventDependency() { check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming)); }
  ~CudaEventDependency() override { cudaEventDestroy(event_); }
  CudaEventDependency(const CudaEventDependency&) = delete;
  CudaEventDependency& operator=(const CudaEventDependency&) = delete;
  void record(cudaStream_t producer) override { check(cudaEventRecord(event_, producer)); }
  void wait(cudaStream_t consumer) override { check(cudaStreamWaitEvent(consumer, event_, 0)); }
};
}  // namespace engram
