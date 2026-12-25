#pragma once
#include "nvme_protocol.h"

namespace engram::nvme {
// Separate V2 descriptor. Keep the V1 Read ABI and its fixed-length callers.
// At most two controller pages; PRP2 is a data-page address, NEVER a PRP list.
struct VariableRead { uint64_t slba, prp1, prp2; uint32_t sector_count; };
struct DmaSpan { uint64_t address, bytes; };

EG_HD inline DmaSpan span(VariableRead r, int index) {
  uint64_t bytes=uint64_t(r.sector_count)*512;
  uint64_t first=4096-(r.prp1&4095);
  if (first>bytes) first=bytes;
  return index ? DmaSpan{r.prp2,bytes-first} : DmaSpan{r.prp1,first};
}
EG_HD inline bool intersect(DmaSpan a, DmaSpan b) {
  if (!a.bytes || !b.bytes) return false;
  return a.address<=b.address ? b.address-a.address<a.bytes : a.address-b.address<b.bytes;
}
EG_HD inline bool valid_variable(VariableRead r, Limits l) {
  if (!l.nsid || l.nsid==0xffffffffu || l.lba_bytes!=512 || l.page_bytes!=4096 ||
      !l.lba_count || l.first_lba>UINT64_MAX-l.lba_count ||
      r.sector_count<1 || r.sector_count>16 || r.slba<l.first_lba ||
      !r.prp1 || (r.prp1&3)) return false;
  uint64_t relative=r.slba-l.first_lba;
  if (relative>=l.lba_count || r.sector_count>l.lba_count-relative) return false;
  DmaSpan first=span(r,0), second=span(r,1);
  if (first.address>UINT64_MAX-(first.bytes-1)) return false;
  if (!second.bytes) return r.prp2==0;
  return second.bytes<=4096 && second.address && !(second.address&4095) &&
      second.address<=UINT64_MAX-(second.bytes-1) && !intersect(first,second);
}
EG_HD inline bool overlaps_variable(VariableRead a, VariableRead b) {
  for (int i=0;i<2;++i) for (int j=0;j<2;++j)
    if (intersect(span(a,i),span(b,j))) return true;
  return false;
}
EG_HD inline Command encode_variable(VariableRead r, uint16_t cid, Limits l) {
  Command c{};
  c.dw[0]=2u | (uint32_t(cid)<<16); c.dw[1]=l.nsid;
  c.dw[6]=uint32_t(r.prp1); c.dw[7]=uint32_t(r.prp1>>32);
  c.dw[8]=uint32_t(r.prp2); c.dw[9]=uint32_t(r.prp2>>32);
  c.dw[10]=uint32_t(r.slba); c.dw[11]=uint32_t(r.slba>>32);
  c.dw[12]=r.sector_count-1;
  return c;
}

template<class R> struct Wire;
template<> struct Wire<Read> {
  EG_HD static bool valid_read(Read r, Limits l) { return valid(r,l); }
  EG_HD static Command command(Read r,uint16_t cid,Limits l) { return encode(r,cid,l); }
  EG_HD static bool overlaps(Read a,Read b) {
    return a.prp1>=b.prp1 ? a.prp1-b.prp1<1024 : b.prp1-a.prp1<1024;
  }
};
template<> struct Wire<VariableRead> {
  EG_HD static bool valid_read(VariableRead r, Limits l) { return valid_variable(r,l); }
  EG_HD static Command command(VariableRead r,uint16_t cid,Limits l) { return encode_variable(r,cid,l); }
  EG_HD static bool overlaps(VariableRead a,VariableRead b) { return overlaps_variable(a,b); }
};
}
