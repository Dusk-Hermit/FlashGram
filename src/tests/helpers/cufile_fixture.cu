// TEST ONLY. Models cuFile completions using pread into mapped host pages.
// This is NOT GDS, peer DMA, or a performance backend. Never linked in release IO.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufile.h>
#include <unistd.h>
#include <vector>
struct File { int fd; };
struct Batch { std::vector<CUfileIOEvents_t> events; };
static CUfileError_t result(bool success=true) {
  CUfileError_t r{}; r.err=success?CU_FILE_SUCCESS:CU_FILE_INTERNAL_ERROR; return r;
}
extern "C" CUfileError_t cuFileDriverOpen() { return result(); }
extern "C" CUfileError_t cuFileDriverClose() { return result(); }
extern "C" CUfileError_t cuFileDriverGetProperties(CUfileDrvProps_t* p) { *p={}; return result(); }
extern "C" CUfileError_t cuFileHandleRegister(CUfileHandle_t* h,CUfileDescr_t* d) {
  auto* f=new File; f->fd=d->handle.fd;
  *h=reinterpret_cast<CUfileHandle_t>(f); return result();
}
extern "C" void cuFileHandleDeregister(CUfileHandle_t h) { delete reinterpret_cast<File*>(h); }
extern "C" CUfileError_t cuFileBufRegister(const void*,size_t,int) { return result(); }
extern "C" CUfileError_t cuFileBufDeregister(const void*) { return result(); }
extern "C" CUfileError_t cuFileBatchIOSetUp(CUfileBatchHandle_t* h,unsigned) { *h=reinterpret_cast<CUfileBatchHandle_t>(new Batch); return result(); }
extern "C" void cuFileBatchIODestroy(CUfileBatchHandle_t h) { delete reinterpret_cast<Batch*>(h); }
extern "C" CUfileError_t cuFileBatchIOSubmit(CUfileBatchHandle_t h,unsigned n,CUfileIOParams_t* p,unsigned) {
  auto* b=reinterpret_cast<Batch*>(h); b->events.clear();
  for(unsigned i=0;i<n;++i) {
    auto* f=reinterpret_cast<File*>(p[i].fh); auto& q=p[i].u.batch;
    if(q.size>12288) return result(false);
    auto read=pread(f->fd,static_cast<char*>(q.devPtr_base)+q.devPtr_offset,q.size,q.file_offset);
    CUfileIOEvents_t e{}; e.cookie=p[i].cookie; e.ret=read;
    bool ok=read==ssize_t(q.size);
    e.status=ok?CUFILE_COMPLETE:CUFILE_FAILED; b->events.push_back(e);
  }
  return result();
}
extern "C" CUfileError_t cuFileBatchIOGetStatus(CUfileBatchHandle_t h,unsigned,unsigned* n,CUfileIOEvents_t* out,timespec*) {
  auto* b=reinterpret_cast<Batch*>(h); unsigned count=std::min<unsigned>(*n,b->events.size());
  for(unsigned i=0;i<count;++i) out[i]=b->events[i];
  b->events.erase(b->events.begin(),b->events.begin()+count); *n=count; return result();
}
extern "C" CUresult CUDAAPI cuFlushGPUDirectRDMAWrites(CUflushGPUDirectRDMAWritesTarget,CUflushGPUDirectRDMAWritesScope) { return CUDA_SUCCESS; }
