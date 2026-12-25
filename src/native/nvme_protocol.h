#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define EG_HD __host__ __device__
#else
#define EG_HD
#endif

namespace engram::nvme {
// Independent implementation of the NVMe PCIe/NVM read wire format. Not libnvm ABI.
struct alignas(64) Command { uint32_t dw[16]; };
struct alignas(16) Completion { uint32_t dw[4]; };
struct Read { uint64_t slba, prp1; };
struct Limits {
  uint64_t first_lba, lba_count;
  uint32_t nsid, lba_bytes, page_bytes;
};
struct State {
  uint32_t sq_tail = 0, cq_head = 0, phase = 1, poisoned = 0;
  uint64_t submitted = 0, completed = 0;
};
enum Error : uint32_t { ok = 0, invalid = 1, timeout = 2, protocol = 3, io_error = 4, poisoned = 5 };
struct Result { uint32_t error, completions, first_status, reserved; };
struct FailureTrace {
  uint64_t started, finished;
  uint32_t cq_head, expected_phase, last_poll, uncached_poll, recorded;
};
static_assert(sizeof(Command) == 64 && sizeof(Completion) == 16);

EG_HD inline bool valid(Read r, Limits l) {
  // V1: one 1KiB READ, no metadata, no PRP list and no cross-MPS-page DMA.
  if (!l.nsid || l.nsid == 0xffffffffu || l.lba_bytes != 512 || l.page_bytes != 4096 ||
      !l.lba_count || l.first_lba > UINT64_MAX - l.lba_count || !r.prp1 ||
      (r.prp1 & 3) || r.prp1 > UINT64_MAX - 1023 || (r.prp1 & 4095) > 3072 ||
      r.slba < l.first_lba) return false;
  uint64_t relative = r.slba - l.first_lba;
  return relative < l.lba_count && l.lba_count - relative >= 2;
}
EG_HD inline Command encode(Read r, uint16_t cid, Limits l) {
  Command c{};
  c.dw[0] = 0x02u | (uint32_t(cid) << 16); // READ, PSDT=PRP, FUSE=0.
  c.dw[1] = l.nsid;
  c.dw[6] = uint32_t(r.prp1); c.dw[7] = uint32_t(r.prp1 >> 32);
  c.dw[10] = uint32_t(r.slba); c.dw[11] = uint32_t(r.slba >> 32);
  c.dw[12] = 1; // Zero-based NLB: two 512B LBAs. Other control bits clear.
  return c;
}
EG_HD inline uint64_t doorbell_offset(uint32_t qid, uint32_t dstrd, bool cq) {
  if (!qid || qid > 65535 || dstrd > 15) return UINT64_MAX;
  return 0x1000ull + (2ull * qid + uint32_t(cq)) * (4ull << dstrd);
}
}
