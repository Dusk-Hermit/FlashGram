#include <cstdlib>
// One controller owner, disjoint HBM IO queue pairs on each GPU. No per-GPU reset.
#define ENGRAM_STREAM_PROBE_HELPERS_ONLY
#include "native_stream_probe.cu"
#include <array>
#include <map>
using engram::stream_bench::StartGate;
struct SharingCase { uint64_t total,seed; };
struct DeviceRun {
  int gpu=0;std::string bdf;unsigned capacity=0,base=0,assigned=0;
  std::vector<OwnedLane> owned;std::vector<Stats> stats;
  Task* tasks=nullptr;uint32_t* expected=nullptr;Lane* lanes=nullptr;Stats* output=nullptr;
  StartGate* gate=nullptr;cudaStream_t normal{},stream{};void* green=nullptr;
  cudaEvent_t end{};bool active=false;
};
static uint64_t host_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void select_aperture(Broker& b,DeviceRun& d) {
  ck(cudaSetDevice(d.gpu));char text[32]{};ck(cudaDeviceGetPCIBusId(text,sizeof(text),d.gpu));
  d.bdf=engram_normalize_pci_bdf(text);require_identity_domain(d.bdf);
  int supported=0;ck(cudaDeviceGetAttribute(&supported,cudaDevAttrGPUDirectRDMASupported,d.gpu));require(supported,"selected GPU lacks RDMA support");
  std::ifstream f(std::filesystem::path("/sys/bus/pci/devices")/d.bdf/"resource");
  std::string a,line;require(bool(std::getline(f,a))&&bool(std::getline(f,line)),"GPU resources unavailable");
  std::istringstream input(line);uint64_t flags;
  require(bool(input>>std::hex>>b.gpu_bar1_first>>b.gpu_bar1_last>>flags)&&b.gpu_bar1_first&&b.gpu_bar1_last>=b.gpu_bar1_first,"GPU aperture invalid");
}
int main(int argc,char** argv) {
  if(argc!=7)return 64;
  std::signal(SIGTERM,SIG_IGN);std::signal(SIGINT,SIG_IGN);
  std::signal(SIGSEGV,fatal);std::signal(SIGBUS,fatal);std::signal(SIGABRT,fatal);
  Broker* b=nullptr;StartGate* gate=nullptr;std::map<int,DeviceRun> devices;
  bool passed=true;unsigned cases_done=0;
  auto finish=[&]{
    if(b)disable(*b); // Global controller quiescence BEFORE any GPU payload/queue unmap.
    for(auto& item:devices){auto& d=item.second;ck(cudaSetDevice(d.gpu));
      if(d.green){require(!eg_green_close(d.green),"green cleanup");d.green=nullptr;}
      if(b)for(auto& x:d.owned)free_lane(*b,x);
      if(d.tasks)ck(cudaFree(d.tasks));if(d.expected)ck(cudaFree(d.expected));
      if(d.lanes)ck(cudaFree(d.lanes));if(d.output)ck(cudaFree(d.output));
      if(d.end)ck(cudaEventDestroy(d.end));if(d.normal)ck(cudaStreamDestroy(d.normal));
    }
    ck(cudaSetDevice(3));if(b){cleanup(b);b=nullptr;}
    if(gate){ck(cudaFreeHost(gate));gate=nullptr;}
  };
  try {
    uint64_t first=std::stoull(argv[5]),count=std::stoull(argv[6]);
    require(first%8==0 && count>=16 && first<=UINT64_MAX-count,"page window bounds");
    require(valid_read_layout(first,4,1),"SSD fit range");
    std::ifstream spec(argv[4]);std::vector<SharingCase> cases;SharingCase c{};
    while(spec>>c.total>>c.seed){
      require(c.total>=8 && c.total<=98304 && c.total%8==0,"batch size");
      cases.push_back(c);
    }
    require(!cases.empty() && cases.size()<=7688,"invalid trial count");
    for(unsigned i=0;i<8;++i){auto& d=devices[i];d.gpu=i;d.capacity=1;d.base=i;}
    unsigned allocated=0;for(auto& item:devices)allocated+=item.second.capacity;
    require(allocated+1<=32,"too many allocated queue IDs");
    // One owner only. Portable MMIO registration exposes the same controller's
    // disjoint doorbell offsets to each GPU's context, without duplicate resets.
    const char *pci=std::getenv("FLASHGRAM_TEST_PCI");
    const char *ack=std::getenv("FLASHGRAM_RESET_ACK");
    const char *serial=std::getenv("FLASHGRAM_TEST_SERIAL");
    require(pci && ack && serial && *serial && *pci && std::string(ack)=="RESET:"+std::string(pci),"must configure dedicated test device and explicit reset approval");
    b=static_cast<Broker*>(open_binding(argv[1],argv[2],pci,ack,serial,3,1,first,count,-1,1,0,false,true,false,allocated+1,true));
    if(!b)throw std::runtime_error(eg_nvme_broker_error());
    require(b->max_read_bytes>=8192&&((*reg(*b,0))&65535)>=1023,"controller queue/read geometry");
    ck(cudaHostAlloc(&gate,sizeof(StartGate),cudaHostAllocMapped|cudaHostAllocPortable));
    unsigned id=2;
    for(auto& item:devices){auto& d=item.second;select_aperture(*b,d);
      ck(cudaHostGetDevicePointer(&d.gate,gate,0));
      ck(cudaStreamCreateWithFlags(&d.normal,cudaStreamNonBlocking));ck(cudaEventCreateWithFlags(&d.end,cudaEventDisableTiming));
      d.owned.resize(d.capacity);std::vector<Lane> views;
      for(auto& x:d.owned){make_lane(*b,x,id++);views.push_back(x.view);}
      ck(cudaMalloc(&d.lanes,views.size()*sizeof(Lane)));ck(cudaMemcpy(d.lanes,views.data(),views.size()*sizeof(Lane),cudaMemcpyHostToDevice));
      ck(cudaMalloc(&d.output,d.capacity*sizeof(Stats)));
    }
    printf("{\"setup\":true,\"controller_reset_attempted\":true,\"single_controller_owner\":true,\"queues_allocated\":%u,\"scratch_reads\":0,\"host_flush_calls\":0}\n",allocated);fflush(stdout);
    std::vector<DeviceRun*> selected;
    for(auto& item:devices){
      auto& d=item.second;selected.push_back(&d);ck(cudaSetDevice(d.gpu));
      void* stream=nullptr;d.green=eg_green_open(d.gpu,2,&stream,&d.assigned);
      require(d.green && d.assigned==2,"two green SMs required");
      d.stream=reinterpret_cast<cudaStream_t>(stream);
      ck(cudaDeviceSynchronize());
    }
    for(auto test:cases){
      constexpr unsigned q=1;
      memset(gate,0,sizeof(*gate));std::atomic_thread_fence(std::memory_order_seq_cst);
      for(auto* d:selected){ck(cudaSetDevice(d->gpu));d->active=true;
        engram::stream_bench::stream_kernel<true><<<q,32,0,d->stream>>>(d->lanes,nullptr,nullptr,0,test.total/8,256,8,0,false,
          test.seed+uint64_t(d->gpu)*(test.total/8),20000000000ull,d->output,8,0,d->gate,d->base,first,count,4,1);
        ck(cudaGetLastError());ck(cudaEventRecord(d->end,d->stream));
      }
      auto all=[&](uint32_t* flags){for(unsigned i=0;i<8;++i)if(!__atomic_load_n(flags+i,__ATOMIC_ACQUIRE))return false;return true;};
      auto wait_flags=[&](uint32_t* flags,uint64_t limit){while(!all(flags)&&host_ns()<limit)std::this_thread::sleep_for(std::chrono::microseconds(100));return all(flags);};
      if(!wait_flags(gate->ready,host_ns()+10000000000ull)){
        __atomic_store_n(&gate->abort,1,__ATOMIC_RELEASE);
        __atomic_store_n(&gate->go,1,__ATOMIC_RELEASE);
        for(auto* d:selected){ck(cudaSetDevice(d->gpu));ck(cudaEventSynchronize(d->end));d->active=false;}
        throw std::runtime_error("queue pair did not reach start gate together");
      }
      uint64_t begin=host_ns();__atomic_store_n(&gate->go,1,__ATOMIC_RELEASE);
      require(wait_flags(gate->closed,begin+40000000000ull),"GPU completion timeout");
      bool ok=true;
      for(auto* d:selected){
        ck(cudaSetDevice(d->gpu));ck(cudaEventSynchronize(d->end));d->active=false;
        d->stats.resize(q);ck(cudaMemcpy(d->stats.data(),d->output,q*sizeof(Stats),cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<q;++i){
          auto& a=d->stats[i];
          ok &= !a.error && !a.nvme_status && a.smid==a.end_smid && a.window_ns>0 &&
             a.submitted==test.total/8 && a.submitted==a.completed &&
             a.completed==a.window_completed && a.bytes==2048*a.completed;
        }
      }
      passed&=ok;++cases_done;
      printf("{\"stream_case\":%u,\"C\":%llu,\"seed\":%llu,\"case_ok\":%s,\"lanes\":[",
         cases_done,(unsigned long long)test.total,(unsigned long long)test.seed,ok?"true":"false");
      for(auto* d:selected)for(unsigned i=0;i<q;++i){
        const auto& a=d->stats[i];
        printf("%s[%d,%u,%u,%llu,%llu,%llu,%u,%u]",(d->gpu||i)?",":"",d->gpu,
          unsigned(d->owned[i].view.q.qid),a.smid,(unsigned long long)a.completed,
          (unsigned long long)a.start_ns,(unsigned long long)a.window_ns,a.error,a.nvme_status);
      }
      printf("]}\n");fflush(stdout);
      if(!ok)break;
    }
    finish();printf("{\"status\":\"%s\",\"clean_close\":true,\"controller_quiesced\":true,\"cases_completed\":%u}\n",passed&&cases_done?"pass":"measurement_failed",cases_done);return passed&&cases_done?0:2;
  }catch(const std::exception& e){
    for(auto& item:devices)if(item.second.active)retain(e.what());
    try{finish();}catch(...){retain("multi-GPU quiesce/cleanup failed");}
    fprintf(stderr,"SHARING_BENCH_FAILED: %s\n",e.what());printf("{\"status\":\"failed_clean\",\"clean_close\":true}\n");return 1;
  }
}
