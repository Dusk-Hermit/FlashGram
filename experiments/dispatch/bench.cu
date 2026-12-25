#include "clock.cuh"
#include "positions.h"
// All cases use the project's publish/status/pull kernels and its pool readers.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <linux/fs.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <stdexcept>
#include <vector>
#include <random>
#include <numeric>
#include <string>
#include <iostream>
#include <atomic>

using U=unsigned long long;
static U stamp(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
  std::chrono::steady_clock::now().time_since_epoch()).count();}
constexpr int cap=4096;
#ifdef LOCAL_FIXTURE
constexpr uint64_t base=0;
#else
constexpr uint64_t base=2097152;
#endif
constexpr uint64_t span=65536;
static U cpu_ns(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return U(t.tv_sec)*1000000000+t.tv_nsec;}
struct Trace { U seen[32]{},reported[32]{}; U cpu=0,start=0,submit=0,returned=0,complete=0,stop=0,queries=0,empty=0; };
struct Collect { U sync=0,wait=0,observed=0,loops=0; };
static Trace records[cap/32];
static Collect controls[cap/32];
static thread_local Trace* active=nullptr;
static int map_wave[span/8];
static bool cpu_wait=false,nap=false,expand=false;
#include "v2_relay.cu"

static void require(bool ok,const char* msg){if(!ok) throw std::runtime_error(msg);}
static void checked(int rc){if(rc)throw std::runtime_error(eg_v2_relay_error());}
template<typename T> T* alloc_dev(int n) {
  T* ptr=nullptr; relay_check(cudaMalloc(&ptr,sizeof(T)*n));return ptr;
}
template<typename T> void send(T* p,const T* src,int n) {
  relay_check(cudaMemcpy(p,src,sizeof(T)*n,cudaMemcpyHostToDevice));
}
int main(int argc,char** argv) {
  setvbuf(stdout,nullptr,_IOLBF,0);
  try{
    require(argc==6,"namespace major minor gpu pci");
    int dev=std::stoi(argv[4]);
    int fd=open(argv[1],O_RDONLY|O_DIRECT|O_CLOEXEC|O_NOFOLLOW);
    struct stat st{}; uint64_t bytes=0;int sector=0;
    require(fd>=0 && !fstat(fd,&st) && !flock(fd,LOCK_SH|LOCK_NB),"read-only open");
    int raw=1;
#ifndef LOCAL_FIXTURE
    require(S_ISBLK(st.st_mode) && major(st.st_rdev)==std::stoul(argv[2]) &&
        minor(st.st_rdev)==std::stoul(argv[3]) && !ioctl(fd,BLKGETSIZE64,&bytes) &&
        bytes==7681501126656ull && !ioctl(fd,BLKSSZGET,&sector) && sector==512,"namespace geometry");
#ifdef EG_RELAY_GDS
    Dl_info lib{};
    require(dladdr((void*)&cuFileBatchIOSubmit,&lib) && lib.dli_fname && getenv("LD_PRELOAD") &&
        !strcmp(lib.dli_fname,getenv("LD_PRELOAD")) && getenv("CUFILE_VISIBLE_DEVICES") &&
        std::string(getenv("CUFILE_VISIBLE_DEVICES"))==argv[4],"cuFile provider or mask mismatch");
#endif
#else
    raw=0; require(S_ISREG(st.st_mode) && st.st_size==span*512,"fixture");
#endif
    relay_check(cudaSetDevice(dev));
    char bus[32]{};
    relay_check(cudaDeviceGetPCIBusId(bus,sizeof(bus),dev));
#ifndef LOCAL_FIXTURE
    require(!strcasecmp(bus,argv[5]),"PCI mismatch");
#endif
    const char* path=argv[1];
    void* pool[4]{};
    cudaStream_t stream;
    relay_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    EgV2View v{};
    v.capacity=cap; v.wave_size=32; v.staging_stride=8192;
    v.lbas=alloc_dev<uint64_t>(cap); v.disks=alloc_dev<int>(cap);
    v.sector_counts=alloc_dev<int>(cap); v.error=alloc_dev<int>(1);v.read_count=alloc_dev<int>(1);
    v.staging=alloc_dev<unsigned char>(32*8192);
    relay_check(cudaMemset(v.disks,0,cap*sizeof(int))); relay_check(cudaMemset(v.error,0,sizeof(int)));
    std::vector<uint64_t> addr(cap);
    std::vector<int> sizes(cap,4),pages(span/8);
    send(v.sector_counts,sizes.data(),cap);
    void *oracle=nullptr; require(!posix_memalign(&oracle,4096,4096),"oracle allocation");
    Clock clk;int opened=0;
    for(;;){
      std::string mode;
      int n,batches,depth,seed,round;
      if(!(std::cin>>mode>>n>>batches>>depth>>seed>>round))break;
      require(n>=0 && n<=batches*32 && batches<=cap/32 && batches>=1 && (depth==1||depth==4) && depth<=batches,"bad shape");
#ifdef EG_RELAY_GDS
      require(mode=="gds50"||mode=="gds0","bad GDS arm");
#else
      require(mode=="host2"||mode=="host4"||mode=="host50"||mode=="host0","bad host arm");
#endif
      cpu_wait=(mode!="host2" && mode!="host4");
      nap=(mode=="gds50"||mode=="host50");
      expand=mode=="host4"||mode=="host50"||mode=="host0";
      if(depth!=opened){
        for(int i=0;i<opened;i++)checked(eg_v2_relay_close(pool[i]));
        for(int i=0;i<depth;i++){
          pool[i]=eg_v2_relay_open(dev,cap,32,1,&path,&base,&span,&raw,0);
          if(!pool[i])throw std::runtime_error(eg_v2_relay_error());
        }
        opened=depth;
      }
      std::iota(pages.begin(),pages.end(),0);
      locations(addr.data(),seed,cap,base);
      for(int j=0;j<cap;j++){map_wave[(addr[j]-base)/8]=j/32;}
      send(v.lbas,addr.data(),cap);send(v.read_count,&n,1);
      relay_check(cudaDeviceSynchronize());
      std::fill_n(records,cap/32,Trace{});std::fill_n(controls,cap/32,Collect{});
      uint64_t before[4]{},after[4]{};
      auto stats=[&](uint64_t *s){for(int i=0;i<depth;i++){
        uint64_t t[4]{};checked(eg_v2_relay_stats(pool[i],t));
        for(int j=0;j<3;j++)s[j]+=t[j];}};
      stats(before);auto cal0=clk.measure(stream);
      printf("{\"ready\":true}\n");
      char go; require(bool(std::cin>>go)&&go=='g',"barrier");
      auto publish=[&](int j){checked(eg_v2_relay_publish(pool[j%depth],&v,j*32,stream));};
      U start=stamp();
      for(int j=0;j<depth;j++)publish(j);
      for(int j=0;j<batches;j++){
        checked(eg_v2_relay_collect(pool[j%depth],&v,j*32,stream));
        if(j+depth<batches)publish(j+depth);
      }
      relay_check(cudaStreamSynchronize(stream));
      U elapsed=stamp()-start;
      printf("{\"finished\":true}\n");
      require(bool(std::cin>>go)&&go=='v',"verify barrier");
      auto cal1=clk.measure(stream);
      Ticks pub=0,ends[32]{};
      relay_check(cudaMemcpyFromSymbol(&pub,pub_start,sizeof(pub)));
      relay_check(cudaMemcpyFromSymbol(ends,pull_done,sizeof(ends)));
      require(n==32 && *std::min_element(ends,ends+32)>pub,"relay time markers");
      stats(after);
      auto real=(n+31)/32;
      require(after[0]-before[0]==unsigned(n)&&after[1]-before[1]==U(n)*((expand||cpu_wait)?4096:2048)
           &&after[2]-before[2]==unsigned(real),"counter mismatch");
      int err=-1;relay_check(cudaMemcpy(&err,v.error,4,cudaMemcpyDeviceToHost));require(!err,"GPU error");
      U cpu=0,reader=0,prep=0,submit=0,status=0,order=0,queries=0,zero=0,sync=0,wait=0,tail=0,loops=0;
      for(int i=0;i<batches;i++){
        auto a=records[i];auto b=controls[i];
        require(bool(a.stop)==(i<real)&&a.stop>=a.start,"worker record mismatch");
        cpu+=a.cpu;reader+=a.stop-a.start;
        if(a.submit){
          prep+=a.submit-a.start;submit+=a.returned-a.submit;status+=a.complete-a.returned;
          order+=a.stop-a.complete;queries+=a.queries;zero+=a.empty;
        }
        sync+=b.sync;wait+=b.wait;loops+=b.loops;
        if(cpu_wait&&a.stop){require(b.observed>=a.stop,"timestamp order");tail+=b.observed-a.stop;}
      }
      float pull=0;
      if(n){
        int begin=(real-1)*32;
        unsigned char gpu[2048];
        for(int j=begin;j<n;j++){
          require(pread(fd,oracle,4096,addr[j]*512)==4096,"payload oracle");
          relay_check(cudaMemcpy(gpu,v.staging+(j-begin)*8192,2048,cudaMemcpyDeviceToHost));
          require(!memcmp(oracle,gpu,2048),"payload mismatch");
        }
        // Separate replay of the last pull, outside all timings above.
        auto r=static_cast<V2Relay*>(pool[(real-1)%depth]);
        cudaEvent_t a,b;relay_check(cudaEventCreate(&a));relay_check(cudaEventCreate(&b));
        relay_check(cudaEventRecord(a,stream));
        for(int i=0;i<32;i++) relay_pull<<<32,128,0,stream>>>(v,begin,r->device_mail);
        relay_check(cudaEventRecord(b,stream));relay_check(cudaEventSynchronize(b));
        relay_check(cudaEventElapsedTime(&pull,a,b));relay_check(cudaEventDestroy(a));relay_check(cudaEventDestroy(b));
      }
      const auto &rec=records[0];
      printf("{\"offset_bounds\":[[%lld,%lld],[%lld,%lld]],\"gpu_zero\":%llu,\"gpu_pull_end_ns\":%llu,",
        cal0.lo,cal0.hi,cal1.lo,cal1.hi,pub,*std::max_element(ends,ends+32)-pub);
      printf("\"marks\":[%llu,%llu,%llu,%llu,%llu],\"lbas\":[",rec.start,rec.submit,rec.returned,rec.complete,rec.stop);
      for(int j=0;j<n;j++)printf("%s%llu",j?",":"",U(addr[j]));
      printf("],\"observed_completions\":[");
      for(int j=0;j<n && rec.seen[j];j++)printf("%s%llu",j?",":"",rec.seen[j]-rec.start);
      printf("],\"completion_by_slot\":[");
      for(int j=0;j<n && rec.reported[j];j++)printf("%s%llu",j?",":"",rec.reported[j]-rec.start);
      printf("],\"worker_cpu_ns\":%llu,\"gpu\":%d,\"arm\":\"%s\",\"n\":%d,\"depth\":%d,\"round\":%d,\"batches\":%d,\"actual\":%d,"
             "\"elapsed_ns\":%llu,\"reader_ns\":%llu,\"prepare_ns\":%llu,\"submit_ns\":%llu,\"status_ns\":%llu,"
             "\"order_ns\":%llu,\"queries\":%llu,\"zero\":%llu,\"sync_ns\":%llu,\"wait_ns\":%llu,"
             "\"observe_lag_ns\":%llu,\"loops\":%llu,\"pull_replay_us\":%.4f,\"bytes\":%llu,\"last_checked\":%d}\n",
             cpu,dev,mode.c_str(),n,depth,round,batches,real,elapsed,reader,prep,submit,status,order,queries,zero,sync,wait,
             tail,loops,pull*1000/32,U(after[1]-before[1]),n?((n-1)%32+1):0);
    }
    for(int i=0;i<opened;i++) checked(eg_v2_relay_close(pool[i]));
    relay_check(cudaStreamDestroy(stream));free(oracle);close(fd);return 0;
  }catch(const std::exception& e){
    fprintf(stderr,"PROBE_ERROR %s\n",e.what());return 1;
  }
}
