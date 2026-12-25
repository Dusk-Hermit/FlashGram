#pragma once
#include <cuda.h>

// Host-assisted qualification is an explicit transport mode, never a silent
// replacement for GPU-only stream ordering or Graph qualification.
enum class EngramNativeVisibility : int { unsupported=-1, owner=0, memops=1, host_diagnostic=2, peer_read_diagnostic=3, peer_read=4 };
inline EngramNativeVisibility engram_native_visibility(int supported, int ordering,
                                                      int options, bool host_diagnostic=false,
                                                      bool peer_read_diagnostic=false, bool peer_read=false) {
  if (!supported) return EngramNativeVisibility::unsupported;
  if(int(host_diagnostic)+int(peer_read_diagnostic)+int(peer_read)>1)return EngramNativeVisibility::unsupported;
  if(peer_read)return EngramNativeVisibility::peer_read;
  if(peer_read_diagnostic)return EngramNativeVisibility::peer_read_diagnostic;
  if (host_diagnostic)
    return options & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST
        ? EngramNativeVisibility::host_diagnostic : EngramNativeVisibility::unsupported;
  if (ordering >= CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER) return EngramNativeVisibility::owner;
  if (options & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_MEMOPS) return EngramNativeVisibility::memops;
  return EngramNativeVisibility::unsupported;
}

// The completion observer must finish and validate the entire command wave
// before host flush; the dependent GPU consumer is submitted only afterwards.
// Exceptions stop the sequence, preventing consumption after any failed gate.
template<class Drain, class Flush, class Consume>
inline void engram_native_host_visibility(Drain drain, Flush flush, Consume consume) {
  drain();
  flush();
  consume();
}
