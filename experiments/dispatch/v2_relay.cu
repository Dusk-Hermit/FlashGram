// V2 relay: CPU exists only here, behind a device descriptor/count interface.
// Independent SSD workers use registered io_uring pools. No pageable payloads,
// main-thread completion polls, dynamic GPU lengths or consumer spin kernels.
#include "components.h"
#include "graph_memops.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void* eg_uring_open_v2(const char*,uint64_t,uint64_t,unsigned,int,int*);
int eg_uring_read_v2(void*,const uint64_t*,const unsigned*,unsigned);
void* eg_uring_buffers(void*);
int eg_uring_pending(void*);
int eg_uring_close(void*);
int eg_uring_stats(void*,uint64_t*);
}
#ifdef EG_RELAY_GDS
#include "gds_pool.h"
#endif
namespace {
thread_local std::string v2_relay_error;
void relay_check(cudaError_t rc) { if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
void relay_driver(CUresult rc) {
  if(rc!=CUDA_SUCCESS) { const char* why=nullptr; cuGetErrorString(rc,&why);
    throw std::runtime_error(std::string(engram_memop_step)+": "+(why?why:"CUDA stream memory operation failed")); }
}
struct alignas(64) RelaySignal { uint32_t value=0,error=0,ready=0; char pad[52]{}; };
struct RelayMailbox {
  RelaySignal requested,done[16];
  uint32_t count,error;
  uint32_t sequence=0;
  uint64_t staging;
  uint64_t lbas[64]; unsigned counts[64]; int disks[64];
  uint64_t host_buffers[16];
};
struct RelayDisk {
  void* reader=nullptr;
  cudaStream_t stream{};
  unsigned char* device_buffer=nullptr;
  bool registered=false;
  std::thread worker;
};
struct V2Relay {
  int device,cap,wave,ndisks,waves;
  std::vector<RelayDisk> disks;
  RelayMailbox *mail=nullptr,*device_mail=nullptr;
  std::atomic<bool> stopping{false};
  int retries=0;
  int next_wave=0;
  int pending_begin=-1;
  cudaStream_t submitted_stream{};
  bool submitted=false;
  explicit V2Relay(int dev,int n,int w,int nd)
      : device(dev),cap(n),wave(w),ndisks(nd),waves(1),disks(nd) {}
  void worker(int disk) {
    auto& d=disks[disk];
    int fatal=0;
#ifdef EG_RELAY_GDS
    if(cudaSetDevice(device)!=cudaSuccess) fatal=105;
#endif
    std::vector<uint32_t> seen(waves,0);
    while(!stopping.load(std::memory_order_acquire)) {
      for(int wave_index=0;wave_index<waves;++wave_index) {
        auto& m=mail[wave_index];
        if(stopping.load(std::memory_order_acquire)) return;
        uint32_t gen=__atomic_load_n(&m.requested.value,__ATOMIC_ACQUIRE);
        if(gen<=seen[wave_index]) continue;
        unsigned sizes[64],n=0; uint64_t lbas[64];
        int error=fatal ? fatal : int(m.error);
        if(!error) for(unsigned i=0;i<m.count;++i) if(m.disks[i]==disk) {
          sizes[n]=m.counts[i]; lbas[n++]=m.lbas[i];
        }
        try {
          if(!error && n) {
            int rc=0;
            for(int attempt=0;;++attempt) {
              Trace local{};
              active=&local;
              if(expand) for(unsigned j=0;j<n;j++) sizes[j]=8;
              local.start=stamp(); local.cpu=cpu_ns();
              rc=eg_uring_read_v2(d.reader,lbas,sizes,n);
              local.cpu=cpu_ns()-local.cpu; local.stop=stamp();
              active=nullptr;
              records[map_wave[(m.lbas[0]-base)/8]]=local;
              if(rc!=-EIO || eg_uring_pending(d.reader)!=0 || attempt>=retries) break;
            }
            if(rc) {
#ifdef EG_RELAY_GDS
              fprintf(stderr,"ENGRAM_GDS_ERROR stage=worker device=%d disk=%d rc=%d pending=%d\n",
                      device,disk,rc,eg_uring_pending(d.reader)); fflush(stderr);
#endif
              error=-rc;
            }
          }
        } catch(...) { error=fatal=101; }
        if(eg_uring_pending(d.reader)>0) fatal=102; // Never free unknown IO ownership.
        __atomic_store_n(&m.done[disk].error,unsigned(error),__ATOMIC_RELAXED);
        __atomic_store_n(&m.done[disk].value,gen,__ATOMIC_RELEASE);
        __atomic_store_n(&m.done[disk].ready,1,__ATOMIC_RELEASE);
        seen[wave_index]=gen;
      }
      std::this_thread::yield();
    }
  }
};
__device__ Ticks pub_start, pull_done[32];
__global__ void relay_publish(EgV2View v,int begin,int disks,RelayMailbox* m) {
  if(!threadIdx.x)pub_start=device_ns();
  __shared__ unsigned gen;
  if(!threadIdx.x) {
    gen=m->sequence;
    if(gen==UINT32_MAX) atomicCAS(v.error,0,104);
    else m->sequence=++gen;
    for(int d=0;d<disks;++d)
      asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(&m->done[d].ready),"r"(0):"memory");
  }
  __syncthreads();
  unsigned n=*v.read_count>begin ? unsigned(*v.read_count-begin) : 0;
  n=min(n,unsigned(v.wave_size));
  if(*v.error) n=0;
  // Empty waves complete entirely on GPU and never overwrite request metadata.
  // Workers accept monotonically increasing (not necessarily consecutive)
  // generations; unconsumed nonempty requests cannot be overwritten because
  // the consumer waits for every worker's completion before reusing this slot.
  if(!n) {
    if(!threadIdx.x) for(int d=0;d<disks;++d) {
      m->done[d].error=0; __threadfence_system();
      asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(&m->done[d].value),"r"(gen):"memory");
      asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(&m->done[d].ready),"r"(1):"memory");
    }
    return;
  }
  if(!threadIdx.x) { m->count=n; m->error=unsigned(*v.error);
    m->staging=reinterpret_cast<uint64_t>(v.staging); }
  int i=threadIdx.x;
  if(i<int(n)) {
    int disk=v.disks[begin+i];
    if(disk<0 || disk>=disks) atomicCAS(v.error,0,4);
    m->lbas[i]=v.lbas[begin+i]; m->counts[i]=v.sector_counts[begin+i]; m->disks[i]=disk;
  }
  __syncthreads();
  if(!i) {
    if(*v.error) { m->count=0; m->error=unsigned(*v.error); }
    __threadfence_system();
    asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(&m->requested.value),"r"(gen):"memory");
  }
}
__global__ void relay_status(RelayMailbox* m,int disks,int* error) {
  int i=threadIdx.x;
  if(i<disks) {
    unsigned generation,status;
    // Acquire the CPU release sequence on its actual flag, then bypass stale
    // system-memory cache lines for the separately published error word.
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(generation):"l"(&m->done[i].value):"memory");
    // Consume the value: ptxas may remove an acquire load with an unused
    // result, even when the inline-assembly statement itself is volatile.
    if(generation!=m->sequence) { atomicCAS(error,0,103); return; }
    asm volatile("ld.global.cv.u32 %0, [%1];":"=r"(status):"l"(&m->done[i].error):"memory");
    if(status) atomicCAS(error,0,int(status));
  }
}
__global__ void relay_pull(EgV2View v,int begin,const RelayMailbox* m) {
  int i=blockIdx.x,read=begin+i;
  if(read>=v.capacity || read>=*v.read_count || *v.error) return;
  int disk=v.disks[read];
  // READ_FIXED buffer j is the j-th request for this SSD in wave order. Derive
  // it cooperatively from immutable device descriptors instead of reading a
  // CPU-written slot map (which otherwise needs its own cache invalidation).
  int lane=threadIdx.x%32,other=begin+lane;
  unsigned peers=__ballot_sync(0xffffffff,lane<i && other<v.capacity &&
      other<*v.read_count && v.disks[other]==disk);
  unsigned slot=__popc(peers);
  size_t stride=8192,bias=0;
#ifdef EG_RELAY_GDS
  stride=GDS_SLOT_BYTES; bias=size_t(v.lbas[read]%8)*512;
  // Match the CPU's identical-envelope coalescing using immutable GPU metadata.
  int first=i;
  for(int j=0;j<i;++j) {
    int previous=begin+j;
    if(v.disks[previous]==disk && v.lbas[previous]/8==v.lbas[read]/8 &&
       (v.lbas[previous]+v.sector_counts[previous]+7)/8==
       (v.lbas[read]+v.sector_counts[read]+7)/8) { first=j; break; }
  }
  peers=__ballot_sync(0xffffffff,lane<first && other<v.capacity &&
      other<*v.read_count && v.disks[other]==disk);
  slot=__popc(peers);
#endif
  const uint4* source=reinterpret_cast<const uint4*>(m->host_buffers[disk]+
      size_t(slot)*stride+bias);
  auto* destination=reinterpret_cast<uint4*>(v.staging+size_t(i)*v.staging_stride);
  // System-memory .cv loads invalidate stale cached host lines. CQ completion
  // precedes the CPU release flag; the stream wait and status stage precede
  // these coalesced loads. No producer CUDA work is submitted from a worker.
  for(int j=threadIdx.x;j<v.sector_counts[read]*32;j+=blockDim.x) {
    uint4 value;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
        :"=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w):"l"(source+j):"memory");
    destination[j]=value;
  }
  __syncthreads();
  if(!threadIdx.x)pull_done[i]=device_ns();
}
void destroy_relay(V2Relay* r) {
  if(!r) return;
  relay_check(cudaSetDevice(r->device));
  if(r->submitted) relay_check(cudaStreamSynchronize(r->submitted_stream));
  r->stopping.store(true,std::memory_order_release);
  for(auto& d:r->disks) if(d.worker.joinable()) d.worker.join();
  for(auto& d:r->disks) if(d.reader && eg_uring_pending(d.reader)>0)
    throw std::runtime_error("relay IO ownership unknown: retain process/pool until recovery");
  for(auto& d:r->disks) {
    if(d.stream) relay_check(cudaStreamDestroy(d.stream));
    if(d.registered) relay_check(cudaHostUnregister(eg_uring_buffers(d.reader)));
    if(d.reader) { int rc=eg_uring_close(d.reader); if(rc) throw std::runtime_error("relay reader close failed"); }
  }
  if(r->mail) relay_check(cudaFreeHost(r->mail));
  delete r;
}
}
extern "C" const char* eg_v2_relay_error() { return v2_relay_error.c_str(); }
extern "C" void* eg_v2_relay_open(int device,int cap,int wave,int nd,
 const char* const* paths,const uint64_t* first,const uint64_t* count,const int* raw,int retries) {
  V2Relay* r=nullptr;
  try {
    if(cap<1 || cap>(1<<24) || wave<1 || wave>32 || nd<1 || nd>16 || !paths || !first || !count || !raw || retries<0 || retries>3)
      throw std::runtime_error("invalid V2 relay configuration");
    relay_check(cudaSetDevice(device));
    r=new V2Relay(device,cap,wave,nd);
    r->retries=retries;
    relay_check(cudaHostAlloc(&r->mail,size_t(r->waves)*sizeof(RelayMailbox),cudaHostAllocMapped));
    for(int i=0;i<r->waves;++i) new(r->mail+i) RelayMailbox{};
    relay_check(cudaHostGetDevicePointer(&r->device_mail,r->mail,0));
    for(int i=0;i<nd;++i) {
      auto& d=r->disks[i]; int error=0;
      d.reader=eg_uring_open_v2(paths[i],first[i],count[i],wave,raw[i],&error);
      if(!d.reader) throw std::runtime_error("V2 io_uring open: "+std::to_string(error));
#ifdef EG_RELAY_GDS
      d.device_buffer=static_cast<unsigned char*>(eg_uring_buffers(d.reader));
#else
      relay_check(cudaHostRegister(eg_uring_buffers(d.reader),size_t(wave)*8192,cudaHostRegisterMapped));
      d.registered=true;
      relay_check(cudaHostGetDevicePointer(&d.device_buffer,eg_uring_buffers(d.reader),0));
#endif
      for(int w=0;w<r->waves;++w) r->mail[w].host_buffers[i]=reinterpret_cast<uint64_t>(d.device_buffer);
      relay_check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
      // Probe the v2 operation itself, not the deprecated v1 device attribute.
      // This already-satisfied wait cannot block; initialization may synchronize.
      relay_driver(cuStreamWaitValue32(d.stream,reinterpret_cast<CUdeviceptr>(
          &r->device_mail[0].done[i].value),0,CU_STREAM_WAIT_VALUE_EQ));
      relay_check(cudaStreamSynchronize(d.stream));
    }
    for(int i=0;i<nd;++i) r->disks[i].worker=std::thread([r,i]{r->worker(i);});
    return r;
  } catch(const std::exception& e) {
    v2_relay_error=e.what();
    try { destroy_relay(r); } catch(const std::exception& cleanup) { v2_relay_error+="; "+std::string(cleanup.what()); }
    return nullptr;
  }
}
extern "C" int eg_v2_relay_publish(void* handle,const EgV2View* view,int begin,void* stream) {
  try {
    auto* r=static_cast<V2Relay*>(handle);
    if(!r || !view || !stream || view->capacity<1 || view->capacity>r->cap || view->wave_size!=r->wave ||
       view->staging_stride!=8192 || begin<0 || begin>=view->capacity || begin%r->wave || r->pending_begin!=-1)
      throw std::runtime_error("V2 relay capacity/wave/generation mismatch");
    relay_check(cudaSetDevice(r->device)); auto s=static_cast<cudaStream_t>(stream);
#ifdef EG_RELAY_GDS
    cudaStreamCaptureStatus capture{};
    relay_check(cudaStreamIsCapturing(s,&capture));
    if(capture!=cudaStreamCaptureStatusNone)
      throw std::runtime_error("GDS host-completion relay requires eager execution");
#endif
    if(r->submitted && s!=r->submitted_stream) throw std::runtime_error("V2 relay requires one serialized IO stream");
    r->submitted=true; r->submitted_stream=s;
    auto* m=r->device_mail;
    relay_publish<<<1,64,0,s>>>(*view,begin,r->ndisks,m);
    relay_check(cudaGetLastError());
    r->pending_begin=begin;
    return 0;
  } catch(const std::exception& e) { v2_relay_error=e.what(); return -1; }
}
extern "C" int eg_v2_relay_collect(void* handle,const EgV2View* view,int begin,void* stream) {
  try {
    auto* r=static_cast<V2Relay*>(handle);
    if(!r || !view || r->pending_begin!=begin || r->submitted_stream!=stream ||
       view->wave_size!=r->wave || view->staging_stride!=8192)
      throw std::runtime_error("relay collect ownership mismatch");
    relay_check(cudaSetDevice(r->device));
    auto s=static_cast<cudaStream_t>(stream);
    auto* m=r->device_mail;
if(cpu_wait) {
    // A CUDA wait on this completion flag can block cuFile's own CUDA work.
    // Finish publishing, then wait on the CPU without enqueueing a GPU wait.
    // The ordinary relay below retains GPU-side waits: its workers use only IO.
    auto &ct=controls[begin/32];
    auto enter=stamp();
    relay_check(cudaStreamSynchronize(s));
    auto synced=stamp(); ct.sync=synced-enter;
    const uint32_t generation=r->mail->sequence;
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(35);
    for(int d=0;d<r->ndisks;++d) {
      auto& done=r->mail->done[d];
      while(__atomic_load_n(&done.ready,__ATOMIC_ACQUIRE)!=1 ||
            __atomic_load_n(&done.value,__ATOMIC_ACQUIRE)!=generation) {
        if(std::chrono::steady_clock::now()>deadline)
          throw std::runtime_error("GDS host completion deadline; buffers still owned by relay");
        ++ct.loops;
        if(nap) std::this_thread::sleep_for(std::chrono::microseconds(50));
        else std::this_thread::yield();
      }
      ct.observed=stamp();ct.wait=ct.observed-synced;
      const unsigned error=__atomic_load_n(&done.error,__ATOMIC_RELAXED);
      if(error) throw std::runtime_error("GDS worker completion error "+std::to_string(error));
    }
} else {
    for(int d=0;d<r->ndisks;++d) {
      CUstreamBatchMemOpParams operation{};
      operation.waitValue.operation=CU_STREAM_MEM_OP_WAIT_VALUE_32;
      operation.waitValue.address=reinterpret_cast<CUdeviceptr>(&m->done[d].ready);
      operation.waitValue.value=1; operation.waitValue.flags=CU_STREAM_WAIT_VALUE_EQ;
      relay_driver(engram_graph_memops(s,1,&operation));
    }
}
    relay_status<<<1,32,0,s>>>(m,r->ndisks,view->error); relay_check(cudaGetLastError());
    relay_pull<<<r->wave,128,0,s>>>(*view,begin,m); relay_check(cudaGetLastError());
    r->pending_begin=-1;
    return 0;
  } catch(const std::exception& e) { v2_relay_error=e.what(); return -1; }
}
extern "C" int eg_v2_relay_wave(void* handle,const EgV2View* view,int begin,void* stream) {
  auto* r=static_cast<V2Relay*>(handle);
  if(!r || !view || begin!=r->next_wave*r->wave) {
    v2_relay_error="V2 relay wave order mismatch"; return -1;
  }
  if(eg_v2_relay_publish(handle,view,begin,stream) ||
     eg_v2_relay_collect(handle,view,begin,stream)) return -1;
  if(++r->next_wave==(view->capacity+r->wave-1)/r->wave) r->next_wave=0;
  return 0;
}
extern "C" int eg_v2_relay_stats(void* handle,uint64_t* out) {
  auto* r=static_cast<V2Relay*>(handle);
  if(!r || !out) return -1;
  // Only valid after caller's explicit test/experiment completion observation.
  for(int d=0;d<r->ndisks;++d) if(eg_uring_stats(r->disks[d].reader,out+4*d)) return -1;
  return 0;
}
extern "C" int eg_v2_relay_close(void* h) {
  try { destroy_relay(static_cast<V2Relay*>(h)); return 0; }
  catch(const std::exception& e) { v2_relay_error=e.what(); return -1; }
}

#ifdef EG_RELAY_GDS

// Read back SDK-effective configuration after a pool has opened the driver.
extern "C" int eg_gds_cache_limits(uint64_t* out) {
  if(!out) return -EINVAL;
  CUfileDrvProps_t props{};
  auto rc=cuFileDriverGetProperties(&props);
  if(rc.err!=CU_FILE_SUCCESS) return -EIO;
  out[0]=props.max_device_cache_size;
  out[1]=props.per_buffer_cache_size;
  return 0;
}

#endif
