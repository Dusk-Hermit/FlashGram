#pragma once
#include "nvme_protocol.h"

namespace engram::nvme {
constexpr uint32_t peer_read_completed = 0x40000000u;

// Experimental BaM-style ordering protocol: after a drained payload wave,
// submit one further READ using an HBM-resident SQ. The controller must fetch
// that new SQE from GPU memory after the earlier completions were observed.
// This completion marker is protocol evidence, not proof of payload bytes.
// Caller must own the GPU SQ/CQ and a distinct scratch DMA page throughout.
template<class Submit>
#ifdef __CUDACC__
__device__
#endif
inline void peer_order_after_wave(Result* result, const State* state,
                                       Read scratch, Limits limits, Submit submit) {
  const Result original=*result;
  if(original.error || !original.completions)return;
  if(state->poisoned || !valid(scratch,limits)) {
    result->error=state->poisoned?poisoned:invalid;
    return;
  }
  Result completion{};
  submit(scratch,&completion);
  if(completion.error || completion.completions!=1) {
    result->error=completion.error?completion.error:protocol;
    result->first_status=completion.first_status;
    return;
  }
  *result=original;
  result->reserved|=peer_read_completed;
}
}
