#pragma once
#include "nvme_engine.cuh"
#include "components.h"
// Model adapter for the run138/139 rolling queue protocol. Planner owns semantic
// dedup/merge and row routing; this kernel owns DMA slots and immediate extraction.
namespace engram::model_stream {
using namespace engram::nvme;
struct Totals { uint64_t calls,submitted,completed,bytes,rows,sq_doorbells,cq_doorbells,high_water,error; };
struct Record { uint64_t layer,dispatch,phase,start,first_submit,first_cq,end,consume_ns,submitted,completed,bytes,rows,sq_doorbells,cq_doorbells,error; };
// Compile-time variants are used only by the private A100 diagnostic broker.
#ifndef EG_NATIVE_QD_STUDY
#define EG_NATIVE_QD_STUDY 0
#endif
#ifndef EG_NATIVE_POOL_MIB
#define EG_NATIVE_POOL_MIB 4
#endif
struct LoopStats {
  uint64_t submit_ns, sq_ring_ns, cq_probe_ns, cq_ring_ns, backoff_ns;
  uint64_t polls, empty_polls, backoffs, depth_at_poll_sum, peak;
};
// In the one-queue diagnostic build, sample evenly spaced submission ordinals.
constexpr unsigned witness_count=32;
struct Witness { uint64_t ordinal, cid, posted, fetched_seen, cq_seen, backlog_at_cq; };
struct ProgressTrace {
  Witness samples[witness_count];
  uint64_t longest_cq_gap, head_advance_after_gap, backlog_after_gap, active_after_gap;
};
struct Profile { Record* records;uint64_t* count;uint32_t capacity;uint32_t* smids=nullptr; LoopStats* loops=nullptr; ProgressTrace* trace=nullptr; };
__device__ inline uint64_t now(){uint64_t n;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(n));return n;}
__device__ inline uint64_t read_word(const uint64_t* p){uint64_t n;asm volatile("ld.global.cg.u64 %0, [%1];":"=l"(n):"l"(p):"memory");return n;}
// For the compact experiment the low 2 MiB contain separate 512 B slots;
// the high 2 MiB retain full 8 KiB slots for longer requests (up to 256 credits).
__device__ __forceinline__ unsigned slot_offset(unsigned slot,unsigned sectors) {
#if EG_NATIVE_QD_STUDY == 1
  return sectors==1 ? slot*512 : (2u<<20)+slot*8192;
#elif EG_NATIVE_QD_STUDY == 5
  return slot*16384;
#else
  return slot*8192;
#endif
}
template<bool Hardware>
__device__ __forceinline__ void consume_queue(Queue q,unsigned char* payload,const uint64_t* prps,EgV2StreamView x,
                       unsigned depth,unsigned batch,uint64_t timeout_cycles,Totals* totals,Profile profile,unsigned record_bytes,unsigned partition,unsigned partitions) {
  unsigned lane=threadIdx.x;auto v=x.view;
  __shared__ unsigned free_slots[512],live[512],read_at[512];
  unsigned free_count=depth,active=0,next=partition,tail=q.state->sq_tail,head=q.state->cq_head,phase=q.state->phase,sq_head=tail;
  for(unsigned i=lane;i<depth;i+=32){free_slots[i]=depth-1-i;live[i]=0;}__syncwarp();
  Record r{};uint64_t progress=clock64();unsigned stop=0,count=0,err=0,high_water=0;
  if(!lane){
    if(profile.capacity){r.start=now();r.layer=x.layer;r.dispatch=x.dispatch?x.dispatch[0]:0;r.phase=x.dispatch?x.dispatch[1]:0;}
    int n=*v.read_count;
    if(partitions>1 ? atomicAdd(v.error,0)!=0 : *v.error!=0)stop=1;
    else if(q.state->poisoned){err=301;stop=1;}
    else if(n<0||n>v.capacity){err=302;stop=1;}
    else count=unsigned(n);
  }
  [[maybe_unused]] LoopStats stats{};
  [[maybe_unused]] uint64_t stamp=0;
  ProgressTrace* trace=nullptr;
  unsigned spacing=1, next_sample=0, next_head_sample=0, fetched=0;
  uint64_t previous_cq=0;
  if constexpr(EG_NATIVE_QD_STUDY==6){
    if(!lane && partitions==1 && profile.trace && *profile.count<profile.capacity){
      trace=profile.trace+*profile.count;
      // Only samples whose ordinal < count will be exported.
      spacing=max(1u,(count+witness_count-1)/witness_count);
      trace->longest_cq_gap=0;
      trace->head_advance_after_gap=trace->backlog_after_gap=trace->active_after_gap=0;
    }
  }
  bool done=false;
  for(;;){
    if(!lane){
      unsigned added=0;
      if constexpr(EG_NATIVE_QD_STUDY==4)stamp=now();
      // A full refill publishes eight SQEs together. An empty queue always makes progress.
      bool refill=EG_NATIVE_QD_STUDY!=2 || free_count>=batch || !active;
      while(refill && !stop && next<count && active<depth && added<batch && (tail+1)%q.depth!=sq_head){
        unsigned n=v.sector_counts[next];uint64_t lba=v.lbas[next];
        if(v.disks[next]!=0||n<1||n>16||lba<q.limits.first_lba||lba-q.limits.first_lba>=q.limits.lba_count||n>q.limits.lba_count-(lba-q.limits.first_lba)) {err=303;stop=1;break;}
        unsigned slot=free_slots[--free_count];
        if constexpr(EG_NATIVE_QD_STUDY==6){
          if(trace && next==next_sample){
            trace->samples[next/spacing]={next,slot,0,0,0,0};
            next_sample+=spacing;
          }
        }
        unsigned offset=slot_offset(slot,n),page=offset/4096;
        VariableRead task{lba,prps[page]+(offset%4096),n>8?prps[page+1]:0,n};
        q.sq[tail]=encode_variable(task,uint16_t(slot),q.limits);read_at[slot]=next;next+=partitions;live[slot]=1;++active;
        if(active>high_water)high_water=active;
        tail=(tail+1)%q.depth;++added;++r.submitted;
      }
      if constexpr(EG_NATIVE_QD_STUDY==4){auto t=now();stats.submit_ns+=t-stamp;stamp=t;}
      if(added){if(profile.capacity&&!r.first_submit)r.first_submit=now();
        if constexpr(EG_NATIVE_QD_STUDY==6){
          if(trace){
            unsigned i=(next-added+spacing-1)/spacing;
            if(i*spacing<next){
              uint64_t posted=now();
              for(;i*spacing<next;++i)trace->samples[i].posted=posted;
            }
          }
        }
        ring<Hardware>(q.sq_db,tail);++r.sq_doorbells;
        if constexpr(EG_NATIVE_QD_STUDY==4)stats.sq_ring_ns+=now()-stamp;
      }
    }
    unsigned retired=0;
    for(unsigned c=0;c<batch;++c){
      unsigned action=0,slot=0,status=0;
      if(!lane){
        if(!active&&(stop||next>=count))action=2;
        else {
          if constexpr(EG_NATIVE_QD_STUDY==4)stamp=now();
          unsigned dw=load_system(q.cq[head].dw+3);
          if(((dw>>16)&1)==phase){
            slot=dw&65535;unsigned route=load_system(q.cq[head].dw+2);status=dw>>17;
            if(slot>=depth||!live[slot]||(route>>16)!=q.qid||(route&65535)>=q.depth){err=304;action=2;q.state->poisoned=1;}
            else {
              if constexpr(EG_NATIVE_QD_STUDY==6){
                if(trace){
                  uint64_t seen=now();
                  unsigned new_head=route&65535;
                  unsigned advance=(new_head+q.depth-sq_head)%q.depth;
                  fetched+=advance;
                  while(next_head_sample<fetched && next_head_sample<next){
                    trace->samples[next_head_sample/spacing].fetched_seen=seen;
                    next_head_sample+=spacing;
                  }
                  unsigned read=read_at[slot];
                  if(read%spacing==0){
                    auto& w=trace->samples[read/spacing];
                    w.cq_seen=seen;w.backlog_at_cq=next-fetched;
                  }
                  if(previous_cq && seen-previous_cq>trace->longest_cq_gap){
                    trace->longest_cq_gap=seen-previous_cq;
                    trace->head_advance_after_gap=advance;
                    trace->backlog_after_gap=next-fetched;
                    trace->active_after_gap=active;
                  }
                  previous_cq=seen;
                }
              }
              sq_head=route&65535;progress=clock64();action=1;if(profile.capacity&&!r.first_cq)r.first_cq=now();
              if(status&0x7ff){err=305;stop=1;}}
          }else if(active&&clock64()-progress>timeout_cycles){err=306;action=2;q.state->poisoned=1;}
          if constexpr(EG_NATIVE_QD_STUDY==4){
            stats.cq_probe_ns+=now()-stamp; ++stats.polls;
            stats.depth_at_poll_sum+=active; stats.empty_polls+=action==0;
          }
        }
      }
      action=__shfl_sync(0xffffffff,action,0);slot=__shfl_sync(0xffffffff,slot,0);status=__shfl_sync(0xffffffff,status,0);
      if(action==2){done=true;break;}if(!action)break;
      __syncwarp();unsigned read=read_at[slot];
      uint64_t started=(!lane&&profile.capacity)?now():0;unsigned invalid=0,copied=0;
      if(!(status&0x7ff)){
        int first=x.group_begin[read],last=x.group_end[read];
        if(first<0||last<first||last>v.capacity)invalid=1;
        else for(int j=first;j<last;++j){
          int u=x.order[j];
          if(u<0||u>=*v.unique_count){invalid=1;break;}
          int po=x.payload_offsets[u],so=x.scale_offsets[u],bytes=v.sector_counts[read]*512;
          const unsigned payload_bytes=record_bytes==264?256:record_bytes;
          if((record_bytes!=256&&record_bytes!=264&&record_bytes!=192&&record_bytes!=160&&record_bytes!=320)||po<0||po%8||po+payload_bytes>bytes||
             (record_bytes==264&&(so<0||so%8||so+8>bytes))){invalid=1;break;}
          auto* src=payload+slot_offset(slot,v.sector_counts[read]);auto* dst=reinterpret_cast<uint64_t*>(v.records+size_t(u)*record_bytes);
          for(unsigned word=lane;word<payload_bytes/8;word+=32)
            dst[word]=read_word(reinterpret_cast<const uint64_t*>(src+po)+word);
          if(!lane&&record_bytes==264)dst[32]=read_word(reinterpret_cast<const uint64_t*>(src+so));
          ++copied;
        }
      }
      __syncwarp();
      if(!lane){
        if(invalid){err=307;stop=1;}
        if(profile.capacity)r.consume_ns+=now()-started;
        r.rows+=copied;++r.completed;r.bytes+=uint64_t(v.sector_counts[read])*512;
        live[slot]=0;free_slots[free_count++]=slot;--active;
        if(++head==q.depth){head=0;phase^=1;}++retired;
      }
    }
    if(!lane&&retired){
      if constexpr(EG_NATIVE_QD_STUDY==4)stamp=now();
      ring<Hardware>(q.cq_db,head);++r.cq_doorbells;
      if constexpr(EG_NATIVE_QD_STUDY==4)stats.cq_ring_ns+=now()-stamp;
    }
    if(done)break;
    if constexpr(EG_NATIVE_QD_STUDY!=3){
      if(!__shfl_sync(0xffffffff,retired,0)){
        if constexpr(EG_NATIVE_QD_STUDY==4)if(!lane)stamp=now();
        __nanosleep(64);
        if constexpr(EG_NATIVE_QD_STUDY==4)if(!lane){stats.backoff_ns+=now()-stamp;++stats.backoffs;}
      }
    }
  }
  if(!lane){
    if(err)atomicCAS(v.error,0,int(err));r.error=err;
    q.state->sq_tail=tail;q.state->cq_head=head;q.state->phase=phase;q.state->submitted+=r.submitted;q.state->completed+=r.completed;
    ++totals->calls;totals->submitted+=r.submitted;totals->completed+=r.completed;totals->bytes+=r.bytes;totals->rows+=r.rows;
    totals->sq_doorbells+=r.sq_doorbells;totals->cq_doorbells+=r.cq_doorbells;totals->high_water=max(totals->high_water,uint64_t(high_water));totals->error|=err;
    if(profile.capacity){r.end=now();uint64_t index=(*profile.count)++;if(index<profile.capacity){
      profile.records[index]=r;
      if constexpr(EG_NATIVE_QD_STUDY==4){
        stats.peak=high_water;
        if(profile.loops)profile.loops[index]=stats;
      }
      if(profile.smids){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));profile.smids[index]=sm;}
    }}
  }
}

template<bool Hardware>
__global__ void consume(Queue q,unsigned char* payload,const uint64_t* prps,EgV2StreamView view,
                       unsigned depth,unsigned batch,uint64_t timeout,Totals* totals,Profile profile,unsigned width=264) {
  if(blockIdx.x==0) consume_queue<Hardware>(q,payload,prps,view,depth,batch,timeout,totals,profile,width,0,1);
}

struct Lane { Queue q;unsigned char* payload;const uint64_t* prps;Totals* totals;Profile profile; };

// A single stream/graph node joins both CTAs before the planner publishes rows.
// Index the final deduplicated READ list, retaining its original group/row routing.
template<bool Hardware>
__global__ void consume_partitioned(Lane first,Lane second,EgV2StreamView view,
                                    unsigned depth,unsigned batch,uint64_t timeout,unsigned width) {
  const Lane& lane=blockIdx.x==0 ? first : second;
  consume_queue<Hardware>(lane.q,lane.payload,lane.prps,view,depth,batch,timeout,
                          lane.totals,lane.profile,width,blockIdx.x,gridDim.x);
}
}
