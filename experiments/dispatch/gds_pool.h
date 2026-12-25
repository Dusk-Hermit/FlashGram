// CPU batch submission, GPU payload buffers. No POSIX/host-payload fallback.
#pragma once
#include <cufile.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mutex>
#include <algorithm>
#include <cstdio>

namespace {
std::mutex gds_driver_mutex;
unsigned gds_driver_users=0;
#ifdef FG_PAD
constexpr size_t GDS_SLOT_BYTES=65536;
#else
constexpr size_t GDS_SLOT_BYTES=12288;
#endif
constexpr size_t FG_ALIGN=GDS_SLOT_BYTES==65536 ? 65536:4096;
 // 16 sectors plus a misaligned 4K envelope.
struct GdsPool {
  int fd=-1; CUfileHandle_t file{}; CUfileBatchHandle_t batch{};
  void* allocation=nullptr; unsigned char* payload=nullptr;
  uint64_t first=0,end=0,commands=0,bytes=0,batches=0,peak=0;
  unsigned capacity=0,pending=0;
  bool driver=false; unsigned registered=0; size_t region=0;
  CUfileIOParams_t params[32]{}; CUfileIOEvents_t events[32]{};
};
int eg_gds_pool_close(void* handle) {
  auto* p=static_cast<GdsPool*>(handle);
  if(!p) return 0;
  if(p->pending) return -EBUSY; // Unknown IO must not lose its DMA allocation.
  if(p->batch) { cuFileBatchIODestroy(p->batch); p->batch=nullptr; }
  while(p->registered) {
    auto rc=cuFileBufDeregister(p->payload+(p->registered-1)*p->region);
    if(rc.err!=CU_FILE_SUCCESS) {
      fprintf(stderr,"ENGRAM_GDS_ERROR stage=deregister cufile=%d cuda=%d; allocation retained\n",int(rc.err),int(rc.cu_err));
      fflush(stderr); return -EIO;
    }
    --p->registered;
  }
  if(p->file) { cuFileHandleDeregister(p->file); p->file=nullptr; }
  if(p->allocation) {
#ifdef EG_RELAY_GDS_TEST
    cudaFreeHost(p->allocation);
#else
    if(cudaFree(p->allocation)!=cudaSuccess) return -EIO;
#endif
    p->allocation=nullptr;
  }
  if(p->fd>=0) { close(p->fd); p->fd=-1; }
  if(p->driver) { std::lock_guard<std::mutex> lock(gds_driver_mutex);
    if(gds_driver_users==1 && cuFileDriverClose().err!=CU_FILE_SUCCESS) return -EIO;
    --gds_driver_users; p->driver=false; }
  delete p; return 0;
}
void* eg_gds_pool_open(const char* path,uint64_t first,uint64_t count,unsigned capacity,int raw,int* error) {
  auto* p=new GdsPool;
  auto fail=[&](int e)->void* { *error=e; eg_gds_pool_close(p); return nullptr; };
  if(!capacity || capacity>32 || !count || count>uint64_t(INT64_MAX)/512 || first%8 || count%8 ||
     first>(uint64_t(INT64_MAX)/512)-count) return fail(EINVAL);
  p->first=first; p->end=first+count; p->capacity=capacity;
  {
    std::lock_guard<std::mutex> lock(gds_driver_mutex);
    if(!gds_driver_users) {
      if(cuFileDriverOpen().err!=CU_FILE_SUCCESS) return fail(ENOTSUP);
#ifndef EG_RELAY_GDS_TEST
      size_t nt=0,lo=0,hi=0,qd=0,bs=0;
      bool parallel=false;
      auto key=CUFILE_PARAM_EXECUTION_MAX_IO_THREADS;
      auto trc=cuFileGetParameterSizeT(key,&nt);
      auto brc=cuFileGetParameterMinMaxValue(key,&lo,&hi);
      auto prc=cuFileGetParameterBool(CUFILE_PARAM_EXECUTION_PARALLEL_IO,&parallel);
      auto drc=cuFileGetParameterSizeT(CUFILE_PARAM_EXECUTION_MAX_IO_QUEUE_DEPTH,&qd);
      auto src=cuFileGetParameterSizeT(CUFILE_PARAM_PROPERTIES_IO_BATCHSIZE,&bs);
      fprintf(stderr,"RUNTIME threads=%zu bounds=%zu..%zu parallel=%d queue=%zu batch=%zu errors=%d/%d/%d/%d/%d\n",
         nt,lo,hi,int(parallel),qd,bs,int(trc.err),int(brc.err),int(prc.err),int(drc.err),int(src.err));
      fflush(stderr);
#endif
      CUfileDrvProps_t props{};
      if(cuFileDriverGetProperties(&props).err!=CU_FILE_SUCCESS ||
         (props.nvfs.dcontrolflags&(1u<<CU_FILE_ALLOW_COMPAT_MODE))) {
        cuFileDriverClose(); return fail(ENOTSUP);
      }
    }
    ++gds_driver_users; p->driver=true;
  }
  // cuFile rejects O_NOFOLLOW descriptors. Python resolves paths before open;
  // fstat and bounded ranges below still validate the actual opened object.
  p->fd=open(path,O_RDONLY|O_DIRECT|O_CLOEXEC);
  struct stat st{}; uint64_t size=0; int sector=0;
  if(p->fd<0 || fstat(p->fd,&st)) return fail(errno?errno:EINVAL);
  if(raw) {
    if(!S_ISBLK(st.st_mode) || ioctl(p->fd,BLKGETSIZE64,&size) ||
       ioctl(p->fd,BLKSSZGET,&sector) || sector!=512) return fail(EINVAL);
  } else { if(!S_ISREG(st.st_mode)) return fail(EINVAL); size=st.st_size; }
  if(p->end>size/512) return fail(ERANGE);
  CUfileDescr_t desc{}; desc.type=CU_FILE_HANDLE_TYPE_OPAQUE_FD; desc.handle.fd=p->fd;
  if(cuFileHandleRegister(&p->file,&desc).err!=CU_FILE_SUCCESS) return fail(ENOTSUP);
#ifdef EG_RELAY_GDS_TEST
  // API-fixture payload lives in mapped host pages. This avoids fabricating
  // peer DMA using CUDA copy engines (which can queue behind the consumer wait).
  if(cudaHostAlloc(&p->allocation,capacity*GDS_SLOT_BYTES+FG_ALIGN-1,cudaHostAllocMapped)!=cudaSuccess) return fail(ENOMEM);
#else
  if(cudaMalloc(&p->allocation,capacity*GDS_SLOT_BYTES+FG_ALIGN-1)!=cudaSuccess) return fail(ENOMEM);
#endif
  p->payload=reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(p->allocation)+FG_ALIGN-1)&~uintptr_t(FG_ALIGN-1));
  unsigned parts=1;
#ifdef FG_SPLIT
  parts=capacity;
#endif
  p->region=capacity*GDS_SLOT_BYTES/parts;
  while(p->registered<parts) {
    auto rc=cuFileBufRegister(p->payload+p->registered*p->region,p->region,0);
    if(rc.err!=CU_FILE_SUCCESS) {
      fprintf(stderr,"REGISTER region %u: cuFile=%d cuda=%d\n",p->registered,int(rc.err),int(rc.cu_err));
      return fail(ENOTSUP);
    }
    ++p->registered;
  }
  if(cuFileBatchIOSetUp(&p->batch,capacity).err!=CU_FILE_SUCCESS) return fail(ENOTSUP);
  *error=0; return p;
}
int eg_gds_pool_read(void* handle,const uint64_t* lbas,const unsigned* counts,unsigned n) {
  auto* p=static_cast<GdsPool*>(handle);
  if(!p || p->pending || !n || n>p->capacity) return -EINVAL;
  unsigned actual=0; uint64_t offsets[32]{},lengths[32]{};
  bool submitted_slot[32]{},seen_slot[32]{};
  for(unsigned i=0;i<n;++i) {
    if(!counts[i] || counts[i]>16 || lbas[i]<p->first || lbas[i]>=p->end || counts[i]>p->end-lbas[i]) return -ERANGE;
    uint64_t start=lbas[i]&~uint64_t(7),end=(lbas[i]+counts[i]+7)&~uint64_t(7);
    if(start<p->first || end>p->end) return -ERANGE;
    offsets[i]=start*512; lengths[i]=(end-start)*512;
    bool duplicate=false;
    for(unsigned j=0;j<i;++j) if(offsets[j]==offsets[i] && lengths[j]==lengths[i]) duplicate=true;
    if(duplicate) continue;
    submitted_slot[i]=true;
    auto& q=p->params[actual++]; q={}; q.mode=CUFILE_BATCH;
    q.fh=p->file; q.opcode=CUFILE_READ; q.cookie=reinterpret_cast<void*>(uintptr_t(i+1));
    #ifdef FG_SPLIT
    q.u.batch.devPtr_base=p->payload+i*GDS_SLOT_BYTES; q.u.batch.devPtr_offset=0;
#else
    q.u.batch.devPtr_base=p->payload; q.u.batch.devPtr_offset=i*GDS_SLOT_BYTES;
#endif
    q.u.batch.file_offset=offsets[i]; q.u.batch.size=lengths[i];
  }
  active->submit=stamp();
  auto submitted=cuFileBatchIOSubmit(p->batch,actual,p->params,0);
  active->returned=stamp();
  if(submitted.err!=CU_FILE_SUCCESS) {
    fprintf(stderr,"ENGRAM_GDS_ERROR stage=submit cufile=%d cuda=%d commands=%u\n",
            int(submitted.err),int(submitted.cu_err),actual); fflush(stderr);
    p->pending=actual; return -EIO; // Conservatively retain on ambiguous submission failure.
  }
  p->pending=actual; p->commands+=actual; ++p->batches;
  p->peak=std::max<uint64_t>(p->peak,actual);
  int result=0;
  auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
  while(p->pending) {
    unsigned completed=p->pending; timespec wait{0,10000000};
    auto status=cuFileBatchIOGetStatus(p->batch,0,&completed,p->events,&wait);
    if(completed && completed<=p->pending) {
      U now=stamp();
      for(unsigned k=0;k<completed;k++) active->seen[actual-p->pending+k]=now;
    }
    ++active->queries; if(!completed) ++active->empty;
    if(status.err!=CU_FILE_SUCCESS) {
      fprintf(stderr,"ENGRAM_GDS_ERROR stage=get_status cufile=%d cuda=%d pending=%u\n",
              int(status.err),int(status.cu_err),p->pending); fflush(stderr); return -EIO;
    }
    if(completed>p->pending) return -EIO;
    for(unsigned j=0;j<completed;++j) {
      auto& event=p->events[j]; uintptr_t slot=reinterpret_cast<uintptr_t>(event.cookie);
      // A duplicate/foreign cookie cannot retire ownership of another IO.
      // Leave pending nonzero on ambiguous status; teardown must retain buffers.
      if(!slot || slot>n || !submitted_slot[slot-1] || seen_slot[slot-1] ||
         (event.status!=CUFILE_COMPLETE && event.status!=CUFILE_FAILED)) return -EPROTO;
      seen_slot[slot-1]=true; active->reported[slot-1]=active->seen[actual-p->pending+j];
      if(event.status!=CUFILE_COMPLETE || event.ret!=ssize_t(lengths[slot-1])) {
        fprintf(stderr,"ENGRAM_GDS_ERROR stage=completion slot=%llu status=%d returned=%lld\n",
                static_cast<unsigned long long>(slot),int(event.status),static_cast<long long>(event.ret));
        fflush(stderr); result=-EIO;
      }
      else p->bytes+=lengths[slot-1];
    }
    p->pending-=completed;
    if(p->pending && std::chrono::steady_clock::now()>deadline) {
      fprintf(stderr,"ENGRAM_GDS_ERROR stage=deadline pending=%u\n",p->pending); fflush(stderr); return -ETIMEDOUT;
    }
    if(!completed) std::this_thread::yield();
  }
  // cuFile's synchronous completion is followed by a host-side CUDA ordering
  // boundary. This is permitted in the CPU-controlled GDS backend only. It
  // does not enqueue a copy itself. cuFile internals MAY synchronize CUDA;
  // the GDS consumer must leave its stream free until host completion.
  active->complete=stamp();
  CUdevice device; int ordering=0;
  if(cuCtxGetDevice(&device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&ordering,CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING,device)!=CUDA_SUCCESS)
    return -ENOTSUP;
  if(ordering<cudaGPUDirectRDMAWritesOrderingOwner &&
     cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                              CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER)!=CUDA_SUCCESS) return -ENOTSUP;
  return result;
}
void* eg_gds_pool_buffers(void* p) { return static_cast<GdsPool*>(p)->payload; }
int eg_gds_pool_pending(void* p) { return static_cast<GdsPool*>(p)->pending; }
int eg_gds_pool_stats(void* handle,uint64_t* out) {
  auto* p=static_cast<GdsPool*>(handle);
  out[0]=p->commands; out[1]=p->bytes; out[2]=p->batches; out[3]=p->peak; return 0;
}
}
#define eg_uring_open_v2 eg_gds_pool_open
#define eg_uring_read_v2 eg_gds_pool_read
#define eg_uring_buffers eg_gds_pool_buffers
#define eg_uring_pending eg_gds_pool_pending
#define eg_uring_close eg_gds_pool_close
#define eg_uring_stats eg_gds_pool_stats
