#pragma once
#include <cstdint>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "nvme_protocol.h"

// Post-failure evidence only. Never a completion/visibility mechanism.
struct EngramPeerSnapshot {
  uint32_t cpu_regs[2], gpu_regs[2]; // Readable CC/CSTS only; no doorbell readback.
  uint32_t bar_sq[16], bar_cq[16], bar_payload[16];
  uint32_t cuda_sq[16], cuda_cq[16], cuda_payload[16];
  uint32_t sq_last[16], cq_pending[4], bar_sq_last[16], bar_cq_pending[4];
  uint32_t sq_last_index,cq_pending_index;
  int bar_slot_status[2];
  int bar_status[3];
  engram::nvme::FailureTrace timeout_trace;
};
struct EngramAdminPeerControl {
  int host_identify_rc, gpu_identify_rc, gpu_status, bar_status;
  uint32_t bar_mismatches, cuda_mismatches;
  uint32_t host_words[16], bar_words[16], cuda_words[16];
};
inline int engram_read_bar_words(const char* path, uint64_t first, uint64_t last,
                                 uint64_t address, uint32_t* words, unsigned count=16, unsigned offset=0) {
  if (!words || !count || count>1024 || offset>4096 || (offset&3) || count*4>4096-offset ||
      address < first || address > last || last-address < 4095 ||
      (first & 4095) || (address & 4095) || address-first > INT64_MAX) return -EINVAL;
  int fd=open(path,O_RDONLY|O_SYNC|O_CLOEXEC);
  if(fd<0)return -errno;
  void* memory=mmap(nullptr,4096,PROT_READ,MAP_SHARED,fd,off_t(address-first));
  int error=errno;close(fd);
  if(memory==MAP_FAILED)return -error;
  auto* source=static_cast<volatile const uint32_t*>(memory)+offset/4;
  for(unsigned i=0;i<count;++i)words[i]=source[i];
  munmap(memory,4096);return 0;
}
