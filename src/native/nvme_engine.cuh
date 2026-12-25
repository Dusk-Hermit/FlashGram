#pragma once
#include "nvme_variable.h"
#include <cuda_runtime.h>

namespace engram::nvme {
struct Queue {
  Command* sq;
  Completion* cq;
  uint32_t *sq_db, *cq_db;
  State* state;
  Limits limits;
  uint32_t depth, qid;
  FailureTrace* failure_trace=nullptr;
};
__device__ inline uint32_t load_system(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
template<bool Hardware> __device__ inline void ring(uint32_t* ptr, uint32_t value) {
  if constexpr (Hardware) {
    // .release.mmio is too new for CUDA 12.6. Fence before a PTX 8.2 MMIO store.
    __threadfence_system();
    asm volatile("st.relaxed.mmio.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
  } else {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
  }
}

// One owner thread per queue; up to depth-1 commands outstanding, bounded batch.
// This reports IO completion ONLY. Payload visibility is a separate binding policy.
template<bool Hardware, class R>
__device__ void run(Queue q, const R* reads, uint32_t n, uint64_t max_cycles, Result* result) {
  *result = {};
  State& s = *q.state;
  if (s.poisoned) { result->error = poisoned; return; }
  if (q.depth < 2 || q.depth > 64 || !q.qid || q.qid > 65535 || n >= q.depth ||
      !max_cycles || s.sq_tail >= q.depth || s.cq_head >= q.depth || s.phase > 1) {
    result->error = invalid; return;
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (!Wire<R>::valid_read(reads[i], q.limits)) { result->error = invalid; return; }
    for (uint32_t j = 0; j < i; ++j)
      if (Wire<R>::overlaps(reads[i], reads[j])) {
        result->error = invalid; return;
      }
  }
  if (!n) return;
  for (uint32_t i = 0; i < n; ++i) {
    q.sq[s.sq_tail] = Wire<R>::command(reads[i], uint16_t(i), q.limits);
    s.sq_tail = (s.sq_tail + 1) % q.depth;
  }
  s.submitted += n;
  ring<Hardware>(q.sq_db, s.sq_tail);
  uint64_t seen = 0, started = clock64();
  while (result->completions < n) {
    Completion* entry = q.cq + s.cq_head;
    uint32_t final_dw = load_system(entry->dw + 3);
    if (((final_dw >> 16) & 1) != s.phase) {
      if (clock64() - started >= max_cycles) {
        result->error = timeout; s.poisoned = 1;
        if constexpr (Hardware) {
          if(q.failure_trace) {
            // Evidence only: do not replace timeout/completion policy with an
            // unqualified alternative RDMA ordering mechanism.
            *q.failure_trace={started,uint64_t(clock64()),s.cq_head,s.phase,final_dw,0,0};
            uint32_t uncached;
            asm volatile("ld.relaxed.mmio.sys.global.u32 %0, [%1];" : "=r"(uncached) : "l"(entry->dw+3) : "memory");
            q.failure_trace->uncached_poll=uncached;
            q.failure_trace->finished=uint64_t(clock64());q.failure_trace->recorded=1;
          }
        }
        return;
      }
      __nanosleep(64); continue;
    }
    uint32_t routing = load_system(entry->dw + 2);
    uint32_t cid = final_dw & 65535, status = final_dw >> 17;
    if (cid >= n || (seen & (1ull << cid)) || (routing >> 16) != q.qid || (routing & 65535) >= q.depth) {
      result->error = protocol; s.poisoned = 1; return;
    }
    seen |= 1ull << cid;
    // SC/SCT determine success; CRD/M/DNR are ancillary status flags.
    if ((status & 0x7ff) && !result->first_status) result->first_status = status;
    if ((status & 0x7ff) && (status & 0x5800)) result->reserved |= 0x80000000u;
    ++result->completions; ++s.completed;
    if (++s.cq_head == q.depth) { s.cq_head = 0; s.phase ^= 1; }
    ring<Hardware>(q.cq_db, s.cq_head);
  }
  if (result->first_status) result->error = io_error; // Drained before reuse, no partial READY.
}
template<bool Hardware, class R>
__global__ void kernel(Queue q, const R* reads, uint32_t n, uint64_t max_cycles, Result* result) {
  if (blockIdx.x == 0 && threadIdx.x == 0) run<Hardware>(q, reads, n, max_cycles, result);
}

// V2 bounded wave: all launch dimensions are static, but the number of requests
// is consumed on GPU. Caller pre-enqueues enough waves for known capacity and
// establishes producer/IO/visibility/extract ordering. No CPU count observation.
template<bool Hardware>
__global__ void variable_wave(Queue q, const VariableRead* reads,
                              const int* device_count, const int* upstream_error,
                              uint32_t capacity, uint32_t begin, uint32_t wave_size,
                              uint64_t cycles, Result* result, uint32_t retries=0) {
  if (blockIdx.x || threadIdx.x) return;
  int total=*device_count;
  if (*upstream_error || total<0 || uint32_t(total)>capacity ||
      !wave_size || wave_size>=q.depth || begin>capacity) {
    *result={invalid,0,0,0}; return;
  }
  uint32_t count=uint32_t(total)>begin ? uint32_t(total)-begin : 0;
  if (count>wave_size) count=wave_size;
  if(!retries) { run<Hardware>(q,reads+begin,count,cycles,result); return; }
  // Retry only a completely drained READ wave. DNR and controller-requested
  // delay are not retried here; timeout/protocol/poison never reuse the buffer.
  for(uint32_t attempt=0;;++attempt) {
    run<Hardware>(q,reads+begin,count,cycles,result);
    if(result->error!=io_error || result->completions!=count || q.state->poisoned ||
       (result->reserved&0x80000000u) || attempt>=retries) {
      result->reserved|=attempt; return;
    }
  }
}
}
