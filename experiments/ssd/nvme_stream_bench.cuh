#pragma once
#include "nvme_engine.cuh"
#include "read_offset.h"

// Experimental direct-CQE consumer. No peer read, host flush or per-wave barrier.
// One warp owns one queue; lanes cooperate on extraction. Only lane 0 mutates
// SQ/CQ indices. Slots are recycled AFTER consumption, not merely after CQE.
namespace engram::stream_bench {
using namespace engram::nvme;
struct Task { uint64_t lba; uint32_t sectors, payload_offset, scale_offset, reserved; };
static_assert(sizeof(Task)==24);
struct StartGate { uint32_t go,abort; uint32_t ready[32],started[32],closed[32]; };
struct Stats {
  uint64_t submitted, completed, bytes, bad_reads, bad_words, checksum;
  uint64_t first_bad_task, first_bad_word, first_actual, first_expected;
  uint64_t sq_doorbells, cq_doorbells, latency_samples, latency_ns_sum, histogram[32];
  uint64_t window_completed,window_bytes,window_ns,drain_ns;
  uint64_t cq_latency_ns_sum, cq_histogram_us4[64], extract_histogram_us4[64];
  uint32_t error, nvme_status, smid, end_smid; uint64_t start_ns;
};
struct Lane { Queue q; unsigned char* payload; uint64_t* prps; uint32_t* extracted; };
EG_HD inline uint64_t mix(uint64_t x) {
  x+=0x9e3779b97f4a7c15ull;x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
  x=(x^(x>>27))*0x94d049bb133111ebull;return x^(x>>31);
}
__device__ inline uint64_t ns_clock() { uint64_t x;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x));return x; }
__device__ inline uint32_t payload_word(const uint32_t* p) {
  uint32_t x;asm volatile("ld.global.cg.u32 %0, [%1];":"=r"(x):"l"(p):"memory");return x;
}
template<bool Hardware>
__global__ void stream_kernel(const Lane* lanes, const Task* tasks,const uint32_t* expected,
    uint32_t pool, uint64_t total, uint32_t in_flight, uint32_t burst,
    uint32_t sample_every, bool verify, uint64_t seed, uint64_t timeout_cycles,Stats* stats,
    uint32_t completion_batch=1,uint64_t duration_ns=0,StartGate* gate=nullptr,uint32_t lane_base=0, uint64_t first_lba=0, uint64_t span=0, uint32_t sectors=1, unsigned mode=0) {
  unsigned t=threadIdx.x;
  Lane l=lanes[blockIdx.x];Queue q=l.q;Stats out{};
  __shared__ uint32_t task_at[512],free_slots[512],live[512];
  __shared__ uint64_t number_at[512],started_at[512];
  uint64_t next=blockIdx.x,last_progress=clock64();
  unsigned active=0,free_count=in_flight;
  for(unsigned i=t;i<in_flight;i+=32){free_slots[i]=in_flight-1-i;live[i]=0;}
  __syncwarp();
  uint32_t tail=q.state->sq_tail,head=q.state->cq_head,phase=q.state->phase,sq_head=tail;
  uint32_t error=0,status=0;
  if(t==0) { asm("mov.u32 %0, %%smid;":"=r"(out.smid));out.first_bad_task=UINT64_MAX; }
  uint64_t window_start=0,deadline=0,cq_seen=0;
  bool expired=false,finished=false;
  if(t==0) {
    if(gate) {
      ring<false>(&gate->ready[lane_base+blockIdx.x],1);
      uint64_t waiting=ns_clock();
      while(!load_system(&gate->go) && ns_clock()-waiting<30000000000ull) __nanosleep(1000);
      if(!load_system(&gate->go) || load_system(&gate->abort)){error=timeout;expired=true;}
    }
    if(gate)ring<false>(&gate->started[lane_base+blockIdx.x],1);
    window_start=ns_clock();deadline=window_start+duration_ns;
    last_progress=clock64();
  }
  for(;;) {
    if(t==0) {
      if(duration_ns && !expired && ns_clock()>=deadline) {
        expired=true;out.window_ns=ns_clock()-window_start;
        if(gate)ring<false>(&gate->closed[lane_base+blockIdx.x],1);
      }
      uint32_t added=0;
      // Refill without draining the queue. A burst is only doorbell coalescing.
      while(!error && !expired && next<total && active<in_flight && added<burst &&
            (tail+1)%q.depth!=sq_head) {
        unsigned slot=free_slots[--free_count];
        unsigned index=0;
        uint64_t word=mix(next+seed);
        uint64_t offset=read_offset(word,span,sectors,mode);
        Task d{first_lba+offset,sectors,0,256,0};
        VariableRead r{d.lba,l.prps[slot*2],d.sectors>8?l.prps[slot*2+1]:0,d.sectors};
        q.sq[tail]=encode_variable(r,uint16_t(slot),q.limits);
        task_at[slot]=index;number_at[slot]=next;
        started_at[slot]=(sample_every && (next/gridDim.x)%sample_every==0)?ns_clock():0;
        live[slot]=1;++active;tail=(tail+1)%q.depth;next+=gridDim.x;++added;++out.submitted;
      }
      if(added) { ring<Hardware>(q.sq_db,tail);++out.sq_doorbells; }
    }
    unsigned consumed=0;
    for(unsigned c=0;c<completion_batch;++c) {
    int action=0;unsigned slot=0,dw=0;
    if(t==0) {
      if(!active && (next>=total || error || expired)) action=2;
      else {
        dw=load_system(q.cq[head].dw+3);
        if(((dw>>16)&1)==phase) {
          uint32_t route=load_system(q.cq[head].dw+2);slot=dw&65535;
          if(slot>=in_flight || !live[slot] || (route>>16)!=q.qid || (route&65535)>=q.depth) {
            error=protocol;action=2;q.state->poisoned=1;
          } else {
            sq_head=route&65535;status=dw>>17;
            if(status&0x7ff) { error=io_error;out.nvme_status=status; }
            action=1;last_progress=clock64();
            if(started_at[slot])cq_seen=ns_clock();
          }
        } else if(clock64()-last_progress>timeout_cycles) {
          error=timeout;action=2;q.state->poisoned=1;
        }
      }
    }
    action=__shfl_sync(0xffffffff,action,0);slot=__shfl_sync(0xffffffff,slot,0);
    status=__shfl_sync(0xffffffff,status,0);
    if(action==2){finished=true;break;}
    if(action==0)break;
    // A CQE is consumed immediately by this warp, inside the SAME kernel.
    __syncwarp();
    unsigned index=task_at[slot];Task d{0,sectors,0,256,0};
    unsigned bad=0,checksum=0,first=UINT32_MAX,actual=0,want=0;
    if(verify && !(status&0x7ff)) for(unsigned w=t;w<66;w+=32) {
      unsigned offset=w<64?d.payload_offset+w*4:d.scale_offset+(w-64)*4;
      uint32_t value=payload_word(reinterpret_cast<const uint32_t*>(l.payload+slot*8192+offset));
      l.extracted[slot*66+w]=value;checksum^=value;
      if(verify) {
        uint32_t ref=expected[index*66+w];
        if(value!=ref) {++bad;if(first==UINT32_MAX){first=w;actual=value;want=ref;}}
      }
    }
    unsigned mask=__ballot_sync(0xffffffff,bad!=0);
    unsigned winner=mask?__ffs(mask)-1:0;
    unsigned first_word=__shfl_sync(0xffffffff,first,winner);
    unsigned first_actual=__shfl_sync(0xffffffff,actual,winner),first_expected=__shfl_sync(0xffffffff,want,winner);
    for(unsigned delta=16;delta;delta/=2){bad+=__shfl_down_sync(0xffffffff,bad,delta);checksum^=__shfl_down_sync(0xffffffff,checksum,delta);}
    __syncwarp(); // every payload load and extraction finished before slot reuse
    if(t==0) {
      ++out.completed;out.bytes+=uint64_t(d.sectors)*512;out.checksum+=checksum;
      if(!duration_ns || ns_clock()<deadline) {++out.window_completed;out.window_bytes+=uint64_t(d.sectors)*512;}
      if(mask) {
        ++out.bad_reads;out.bad_words+=bad;
        if(out.first_bad_task==UINT64_MAX) {out.first_bad_task=number_at[slot];out.first_bad_word=first_word;out.first_actual=first_actual;out.first_expected=first_expected;}
      }
      if(started_at[slot]) {
        uint64_t elapsed=ns_clock()-started_at[slot];unsigned bin=elapsed?63-__clzll(elapsed):0;if(bin>31)bin=31;
        uint64_t cq_elapsed=cq_seen-started_at[slot];out.cq_latency_ns_sum+=cq_elapsed;
        ++out.cq_histogram_us4[cq_elapsed/4000<63?cq_elapsed/4000:63];
        ++out.extract_histogram_us4[elapsed/4000<63?elapsed/4000:63];
        ++out.histogram[bin];++out.latency_samples;out.latency_ns_sum+=elapsed;
      }
      live[slot]=0;free_slots[free_count++]=slot;--active;
      if(++head==q.depth){head=0;phase^=1;}
      ++consumed;
    }
    } // Consume only already-ready CQEs; never wait to fill a completion batch.
    if(t==0 && consumed){ring<Hardware>(q.cq_db,head);++out.cq_doorbells;}
    if(finished)break;
    if(!__shfl_sync(0xffffffff,consumed,0))__nanosleep(64);
  }
  if(t==0) {
    asm volatile("mov.u32 %0, %%smid;":"=r"(out.end_smid));out.start_ns=window_start;
    if(!out.window_ns)out.window_ns=ns_clock()-window_start;
    out.drain_ns=ns_clock()-window_start-out.window_ns;
    if(gate)ring<false>(&gate->closed[lane_base+blockIdx.x],1);
    q.state->sq_tail=tail;q.state->cq_head=head;q.state->phase=phase;
    q.state->submitted+=out.submitted;q.state->completed+=out.completed;
    out.error=error;stats[blockIdx.x]=out;
  }
}
}
