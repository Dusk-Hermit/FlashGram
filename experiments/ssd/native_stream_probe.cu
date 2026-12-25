// Standalone benchmark: use the reviewed controller setup, NOT the model API.
#include "nvme_broker.cu"
#include "nvme_stream_bench.cuh"
#include <vector>
#include <iostream>
#include <csignal>
#include <algorithm>
extern "C" void* eg_green_open(int,unsigned,void**,unsigned*);
extern "C" int eg_green_close(void*);
extern "C" const char* eg_resource_error();
using engram::stream_bench::Task;
using engram::stream_bench::Lane;
using engram::stream_bench::Stats;
struct Case { uint64_t total;unsigned queues,depth,burst,green,verify,sample; };
struct OwnedLane {
  Lane view{};void *sqalloc=nullptr,*cqalloc=nullptr,*sqmem=nullptr,*cqmem=nullptr,*allocation=nullptr;
  nvm_dma_t *sq=nullptr,*cq=nullptr,*dma=nullptr;bool extra=false;
};
static void retain(const char* s) {
  fprintf(stderr,"RETAIN_NATIVE_MAPPINGS: %s\n",s);fflush(stderr);
  for(;;)sleep(1);
}
static void fatal(int){retain("fatal signal during standalone benchmark");}
static void make_lane(Broker& b,OwnedLane& x,unsigned id) {
  x.view.q=b.q;
  x.view.q.depth=1024;
  if(id>1) {
    x.extra=true;
    gpu_queue_page(b,&x.sqalloc,&x.sqmem,&x.sq);
    gpu_queue_page(b,&x.cqalloc,&x.cqmem,&x.cq);
    require(x.sq->page_size==4096 && x.cq->page_size==4096 && x.sq->n_ioaddrs>=16 && x.cq->n_ioaddrs>=16,"queue DMA page size/count");
    // PC=1 requires physically contiguous bus pages for the entire SQ/CQ.
    for(unsigned page=0;page<16;++page)
      require(x.sq->ioaddrs[page]==x.sq->ioaddrs[0]+page*4096 &&
              x.cq->ioaddrs[page]==x.cq->ioaddrs[0]+page*4096,"noncontiguous queue peer pages");
    x.view.q.sq=static_cast<Command*>(x.sqmem);x.view.q.cq=static_cast<Completion*>(x.cqmem);
    x.view.q.qid=id;x.view.q.failure_trace=nullptr;
    x.view.q.state=nullptr;
    ck(cudaMalloc(&x.view.q.state,sizeof(State)));ck(cudaMemset(x.view.q.state,0,sizeof(State)));
    State state{};ck(cudaMemcpy(x.view.q.state,&state,sizeof(state),cudaMemcpyHostToDevice));
    b.rpc(5,x.cq->ioaddrs[0],(1023u<<16)|id,1);
    b.rpc(1,x.sq->ioaddrs[0],(1023u<<16)|id,(id<<16)|1);
    void* mmio=nullptr;ck(cudaHostGetDevicePointer(&mmio,const_cast<void*>(b.ctrl->mm_ptr),0));
    uint64_t s=doorbell_offset(id,b.ctrl->dstrd,false),c=doorbell_offset(id,b.ctrl->dstrd,true);
    require(c+4<=b.ctrl->mm_size,"MMIO mapping too small for queue count");
    x.view.q.sq_db=reinterpret_cast<uint32_t*>(static_cast<char*>(mmio)+s);
    x.view.q.cq_db=reinterpret_cast<uint32_t*>(static_cast<char*>(mmio)+c);
  }
  constexpr size_t bytes=512*8192;
  ck(cudaMalloc(&x.allocation,bytes+65536));
  x.view.payload=reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(x.allocation)+65535)&~uintptr_t(65535));
  unsigned sync=1;
  require(cuPointerSetAttribute(&sync,CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,reinterpret_cast<CUdeviceptr>(x.view.payload))==CUDA_SUCCESS,"payload registration attribute");
  require(b.api.nvm_dma_map_device_(&x.dma,b.ctrl,x.view.payload,bytes)==0,"payload peer mapping");
  require(x.dma && x.dma->page_size==4096 && x.dma->n_ioaddrs>=1024 &&
    engram_dma_within_aperture(b.gpu_bar1_first,b.gpu_bar1_last,x.dma->page_size,x.dma->n_ioaddrs,x.dma->ioaddrs,bytes),"payload DMA geometry");
  ck(cudaMalloc(&x.view.prps,1024*sizeof(uint64_t)));
  ck(cudaMemcpy(x.view.prps,x.dma->ioaddrs,1024*sizeof(uint64_t),cudaMemcpyHostToDevice));
  ck(cudaMalloc(&x.view.extracted,512*264));ck(cudaMemset(x.view.payload,0xa5,bytes));
}
static void free_lane(Broker& b,OwnedLane& x) {
  // Only after controller RDY=0, including on errors.
  if(x.dma)b.api.nvm_dma_unmap_(x.dma);
  if(x.sq)b.api.nvm_dma_unmap_(x.sq);if(x.cq)b.api.nvm_dma_unmap_(x.cq);
  if(x.allocation)ck(cudaFree(x.allocation));if(x.sqalloc)ck(cudaFree(x.sqalloc));if(x.cqalloc)ck(cudaFree(x.cqalloc));
  if(x.view.prps)ck(cudaFree(x.view.prps));if(x.view.extracted)ck(cudaFree(x.view.extracted));
  if(x.extra && x.view.q.state)ck(cudaFree(x.view.q.state));
}
