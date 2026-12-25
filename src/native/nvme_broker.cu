#include "queue_placement.cuh"
// Optional libnvm (NOT BaM's modified ABI) mapping/admin provider. Independent code.
// Built against enfiskutensykkel/ssd-gpu-dma da5aadeac7390bc649dfec846506cf5efaf39128.
// Explicitly acknowledged, exclusive read-only experiments; standalone or owner-managed.
#include "nvme_engine.cuh"
#include "graph_memops.h"
#include "dma_geometry.h"
#include "native_visibility.h"
#include "nvme_peer_ordering.h"
#include "native_identity.h"
#include "nvme_controller_geometry.h"
#include "native_peer_snapshot.h"
#include "native_admin_direction.h"
#include "components.h"
#include "nvme_stream_model.cuh"
#include <cuda.h>
#include <nvm_ctrl.h>
#include <nvm_dma.h>
#include <nvm_aq.h>
#include <nvm_admin.h>
#include <nvm_rpc.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

extern "C" cudaError_t eg_nvme_launch(engram::nvme::Queue, const engram::nvme::Read*,
 uint32_t, uint64_t, engram::nvme::Result*, cudaStream_t);
extern "C" cudaError_t eg_nvme_variable_wave_launch(engram::nvme::Queue,
 const engram::nvme::VariableRead*,const int*,const int*,uint32_t,uint32_t,uint32_t,
 uint64_t,engram::nvme::Result*,cudaStream_t,uint32_t);
namespace {
using namespace engram::nvme;
thread_local char last_error[1024];
thread_local const char* binding_stage="idle";
thread_local bool binding_reset_attempted=false;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void require(bool b, const char* s) { if (!b) throw std::runtime_error(s); }
struct Api {
  void* lib;
#define FN(name) decltype(&name) name##_;
  FN(nvm_ctrl_init) FN(nvm_ctrl_free) FN(nvm_dma_map_host) FN(nvm_dma_map_device) FN(nvm_dma_unmap)
  FN(nvm_aq_create) FN(nvm_aq_destroy) FN(nvm_admin_ctrl_info) FN(nvm_admin_ns_info) FN(nvm_raw_rpc)
#undef FN
  explicit Api(const char* path) {
    lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    require(lib != nullptr, "cannot load exact libnvm shared library");
#define LOAD(name) name##_ = reinterpret_cast<decltype(&name)>(dlsym(lib, #name)); require(name##_ != nullptr, "missing " #name);
    LOAD(nvm_ctrl_init) LOAD(nvm_ctrl_free) LOAD(nvm_dma_map_host) LOAD(nvm_dma_map_device) LOAD(nvm_dma_unmap)
    LOAD(nvm_aq_create) LOAD(nvm_aq_destroy) LOAD(nvm_admin_ctrl_info) LOAD(nvm_admin_ns_info) LOAD(nvm_raw_rpc)
#undef LOAD
  }
};
static_assert(EG_NATIVE_POOL_MIB==2 || EG_NATIVE_POOL_MIB==4 || EG_NATIVE_POOL_MIB==8);
constexpr size_t stream_pool_bytes=size_t(EG_NATIVE_POOL_MIB)<<20;
constexpr unsigned stream_slot_stride=EG_NATIVE_QD_STUDY==5 ? 16384u : 8192u;
static_assert(EG_NATIVE_QD_STUDY!=1 || EG_NATIVE_POOL_MIB==4);
struct Broker {
  Api api;
  int fd = -1, device = 0;
  nvm_ctrl_t* ctrl = nullptr; nvm_aq_ref aq = nullptr;
  void *aq_mem = nullptr, *sq_mem = nullptr, *cq_mem = nullptr, *allocation = nullptr;
  void *sq_allocation = nullptr, *cq_allocation = nullptr;
  void *ordering_allocation=nullptr, *ordering_mem=nullptr;
  nvm_dma_t* ordering_dma=nullptr;
  bool peer_read_runtime=false,streaming=false;
  unsigned stream_qd=32,stream_batch=8;
  int exclusive_smem=0;
  size_t payload_map_bytes=0;
  engram::model_stream::Totals* stream_totals=nullptr;
  engram::model_stream::Profile stream_profile{};
  nvm_dma_t *aq_dma = nullptr, *sq_dma = nullptr, *cq_dma = nullptr, *payload_dma = nullptr;
  unsigned char *payload = nullptr, *compact = nullptr;
  Queue q{}; Read* reads = nullptr; Result* result = nullptr;
  uint64_t* prps = nullptr;
  VariableRead* variable_reads=nullptr;
  int *variable_count=nullptr,*variable_slots=nullptr;
  uint64_t max_read_bytes=0;
  uint64_t gpu_bar1_first=0,gpu_bar1_last=0;
  bool flush_remote_writes=false;
  bool host_flush_diagnostic=false;
  bool peer_read_diagnostic=false;
  double host_diagnostic_drain_us=0,host_diagnostic_flush_us=0;
  uint64_t explicit_host_flush_calls=0;
  int owner_fd=-1;
  uint32_t owner_qid=1;
  bool v2=false,v2_submitted=false;
  cudaStream_t v2_stream{};
  cudaEvent_t issued{}, consumed{};
  bool cq_created = false, sq_created = false, hazard = false, busy = false, released = false, borrowed = false;
  cudaStream_t consumer{};
  std::string reset_ack;
  bool reset_started = false, quiesced = false, bar_registered = false;
  explicit Broker(const char* library) : api(library) {}
  uint32_t rpc(uint32_t opcode, uint64_t prp, uint32_t dw10, uint32_t dw11) {
    if(owner_fd>=0) {
      uint64_t request[4]={opcode,prp,dw10,dw11},response=1;
      auto transfer=[&](void* data,size_t bytes,bool write) {
        auto* p=static_cast<unsigned char*>(data);
        while(bytes) {
          auto n=write?send(owner_fd,p,bytes,MSG_NOSIGNAL):recv(owner_fd,p,bytes,0);
          if(n<0 && errno==EINTR) continue;
          require(n>0,"controller owner disconnected; keep DMA mappings alive");
          p+=n; bytes-=n;
        }
      };
      transfer(request,sizeof(request),true); transfer(&response,sizeof(response),false);
      require(!response,"controller owner rejected queue operation; retain mappings");
      return 0;
    }
    nvm_cmd_t cmd{}; nvm_cpl_t cpl{};
    cmd.dword[0] = opcode; cmd.dword[6] = uint32_t(prp); cmd.dword[7] = uint32_t(prp >> 32);
    cmd.dword[10] = dw10; cmd.dword[11] = dw11;
    int rc = api.nvm_raw_rpc_(aq, &cmd, &cpl);
    if (rc || ((cpl.dword[3] >> 17) & 0x7ff)) {
      hazard = true; throw std::runtime_error("admin RPC failed: DMA ownership uncertain; retain mappings, quiesce controller");
    }
    return cpl.dword[0];
  }
};
struct PeerReadSubmit {
  Queue queue;
  __device__ void operator()(Read scratch,Result* completion) const {
    run<true>(queue,&scratch,1,20000000000ull,completion);
  }
};
__global__ void peer_read_visibility(Queue queue,uint64_t scratch_prp,Result* result) {
  if(blockIdx.x || threadIdx.x)return;
  // Dedicated peer-mapped allocation; never overlaps V1/V2 payload slots.
  Read scratch{queue.limits.first_lba,scratch_prp};
  peer_order_after_wave(result,queue.state,scratch,queue.limits,PeerReadSubmit{queue});
}
void payload_visibility(Broker& b,cudaStream_t stream) {
  if(b.peer_read_diagnostic || b.peer_read_runtime) {
    peer_read_visibility<<<1,1,0,stream>>>(b.q,b.ordering_dma->ioaddrs[0],b.result);
    ck(cudaGetLastError());return;
  }
  if(!b.flush_remote_writes) return;
  CUstreamBatchMemOpParams operation{};
  operation.flushRemoteWrites.operation=CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES;
  require(engram_graph_memops(stream,1,&operation)==CUDA_SUCCESS,
          "GPU-side remote-write flush unavailable; never substitute a CPU sync");
}
volatile uint32_t* reg(Broker& b, size_t offset) {
  return reinterpret_cast<volatile uint32_t*>(static_cast<volatile char*>(b.ctrl->mm_ptr) + offset);
}
void wait_rdy(Broker& b, bool ready) {
  auto ms = std::min<uint64_t>(120000, std::max<uint64_t>(1000, b.ctrl->timeout));
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (bool(*reg(b, 0x1c) & 1) != ready) {
    require(std::chrono::steady_clock::now() < deadline, "controller RDY timeout: DMA ownership uncertain; keep mappings pinned");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
void disable(Broker& b) {
  *reg(b, 0x14) = *reg(b, 0x14) & ~1u;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  wait_rdy(b, false); b.quiesced = true;
}
void validate_controller_geometry(Broker& b) {
  require(b.ctrl && b.ctrl->mm_ptr && b.ctrl->mm_size >= 8,
          "controller CAP mapping unavailable");
  const uint64_t cap = *reinterpret_cast<volatile const uint64_t*>(b.ctrl->mm_ptr);
  const auto before = b.ctrl->max_entries;
  const bool accepted = engram_controller_geometry(cap, b.ctrl->page_size, b.ctrl->max_entries);
  std::printf("{\"controller_cap\":\"0x%016llx\",\"cap_queue_entries\":%u,\"cap_mpsmin\":%u,\"cap_mpsmax\":%u,\"libnvm_page_size\":%zu,\"libnvm_entries_before\":%u,\"libnvm_entries_effective\":%u,\"controller_geometry_accepted\":%s}\n",
      static_cast<unsigned long long>(cap), uint32_t(cap & 0xffff)+1u,
      unsigned((cap>>48)&15u), unsigned((cap>>52)&15u), b.ctrl->page_size,
      unsigned(before), unsigned(b.ctrl->max_entries), accepted?"true":"false");
  std::fflush(stdout);
  require(accepted, "unsupported or inconsistent controller CAP/MPS/MQES; see geometry receipt");
}
void correct_admin_geometry(Broker& b) {
  // The pinned original libnvm reset code interchanges AQA ACQS/ASQS sizes and
  // ignores its reset return code. Correct it BEFORE sending any admin command.
  auto configuration = *reg(b, 0x14);
  disable(b);
  uint32_t sq = std::min<uint32_t>(b.ctrl->max_entries, 4096 / 64);
  uint32_t cq = std::min<uint32_t>(b.ctrl->max_entries, 4096 / 16);
  *reg(b, 0x24) = ((cq - 1) << 16) | (sq - 1);
  // This exclusive provider polls admin completions and installs no IRQ
  // handler. Mask legacy/MSI vectors before issuing any admin command.
  *reg(b, 0x0c) = UINT32_MAX;
  *reg(b, 0x14) = configuration | 1u;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  wait_rdy(b, true); b.quiesced = false;
  require(!(*reg(b, 0x1c) & 2), "controller fatal status after admin initialization");
}
void cleanup(Broker* b) {
  if(b->owner_fd>=0) {
    if(b->sq_created) { b->rpc(0,0,b->owner_qid,0); b->sq_created=false; }
    if(b->cq_created) { b->rpc(4,0,b->owner_qid,0); b->cq_created=false; }
  }
  if (b->reset_started && !b->quiesced) disable(*b);
  if (b->aq) b->api.nvm_aq_destroy_(b->aq);
  for (auto dma : {b->ordering_dma, b->payload_dma, b->sq_dma, b->cq_dma, b->aq_dma}) if (dma) b->api.nvm_dma_unmap_(dma);
  if (b->bar_registered) cudaHostUnregister(const_cast<void*>(b->ctrl->mm_ptr));
  if(b->ordering_allocation) cudaFree(b->ordering_allocation);
  if(b->allocation) cudaFree(b->allocation); if(b->compact) cudaFree(b->compact);
  if(b->prps) cudaFree(b->prps); if(b->reads) cudaFree(b->reads);
  if(b->result) cudaFree(b->result); if(b->q.state) cudaFree(b->q.state);
  if(b->q.failure_trace)cudaFree(b->q.failure_trace);
  if(b->variable_reads) cudaFree(b->variable_reads); if(b->variable_count) cudaFree(b->variable_count);
  if(b->variable_slots) cudaFree(b->variable_slots);
  if(b->stream_totals) cudaFree(b->stream_totals);
  if(b->stream_profile.records) cudaFree(b->stream_profile.records);
  if(b->stream_profile.trace) cudaFree(b->stream_profile.trace);
  if(b->stream_profile.loops) cudaFree(b->stream_profile.loops);
  if(b->stream_profile.smids) cudaFree(b->stream_profile.smids);
  if(b->stream_profile.count) cudaFree(b->stream_profile.count);
  if (b->consumed) cudaEventDestroy(b->consumed); if (b->issued) cudaEventDestroy(b->issued);
  if (b->ctrl) b->api.nvm_ctrl_free_(b->ctrl);
  if (b->fd >= 0) close(b->fd);
  if(b->sq_allocation) cudaFree(b->sq_allocation);
  if(b->cq_allocation) cudaFree(b->cq_allocation);
  free(b->aq_mem);
  dlclose(b->api.lib); delete b;
}
void host_page(Broker& b, void** memory, nvm_dma_t** dma, size_t bytes) {
  require(posix_memalign(memory, 4096, bytes) == 0, "host allocation failed");
  std::memset(*memory, 0, bytes);
  require(b.api.nvm_dma_map_host_(dma, b.ctrl, *memory, bytes) == 0, "libnvm host DMA registration failed");
  require(*dma && engram_dma_covers((*dma)->page_size, (*dma)->n_ioaddrs, (*dma)->ioaddrs, bytes),
          "incomplete or invalid host DMA mapping; controller initialization refused");
}
void gpu_queue_page(Broker& b,void** allocation,void** memory,nvm_dma_t** dma) {
  // NVIDIA peer pinning uses 64KiB GPU pages. Own the full aligned window;
  // the depth-64 NVMe SQ/CQ each fits in its first 4KiB controller page.
  constexpr size_t peer_page=65536;
  ck(cudaMalloc(allocation,2*peer_page));
  *memory=reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(*allocation)+peer_page-1)&~uintptr_t(peer_page-1));
  unsigned int sync=1;
  require(cuPointerSetAttribute(&sync,CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                reinterpret_cast<CUdeviceptr>(*memory))==CUDA_SUCCESS,"GPU queue SYNC_MEMOPS setup failed");
  ck(cudaMemset(*memory,0,peer_page));
  ck(cudaDeviceSynchronize()); // Initialization only, before publishing queue addresses.
  require(b.api.nvm_dma_map_device_(dma,b.ctrl,*memory,peer_page)==0,"GPU queue peer DMA registration failed");
  require(*dma && engram_dma_covers((*dma)->page_size,(*dma)->n_ioaddrs,(*dma)->ioaddrs,peer_page),
          "incomplete or invalid GPU queue DMA geometry");
  require(engram_dma_within_aperture(b.gpu_bar1_first,b.gpu_bar1_last,(*dma)->page_size,
                (*dma)->n_ioaddrs,(*dma)->ioaddrs,peer_page),"GPU queue DMA mapping outside owner BAR1 aperture");
}
void require_identity_domain(const std::string& bdf) {
  namespace fs = std::filesystem;
  auto device = fs::path("/sys/bus/pci/devices") / bdf;
  require(fs::is_directory(device), "PCI sysfs identity unavailable; refusing peer DMA");
  auto group = device / "iommu_group";
  if (!fs::exists(group)) return; // No IOMMU attached to this function.
  std::ifstream type(group / "type"); std::string mode;
  require(bool(type >> mode) && mode == "identity", "translated/unknown IOMMU domain; original libnvm requires verified 1:1 DMA addresses");
}
void validate_target(const char* path, const char* bdf, const char* ack) {
  namespace fs = std::filesystem;
  require(std::string(ack) == "RESET:" + std::string(bdf), "explicit controller reset acknowledgement required");
  fs::path driver("/sys/bus/pci/drivers/libnvm helper");
  require(fs::is_directory(driver), "pinned libnvm helper driver is not bound; never auto-unbind");
  size_t controllers = 0;
  for (auto& p : fs::directory_iterator(driver)) {
    auto name = p.path().filename().string();
    if (name.size() == 12 && name[4] == ':' && name[7] == ':' && name[10] == '.') {
      ++controllers;
    }
  }
  require(fs::exists(driver / bdf), "selected controller is not libnvm-bound");
  struct stat info{};
  require(stat(path,&info)==0 && S_ISCHR(info.st_mode),"invalid controller character device");
  size_t nodes = 0; bool exact_node=false;
  for (auto& p : fs::directory_iterator("/dev")) {
    struct stat candidate{};
    if (p.path().filename().string().rfind("libnvm", 0) == 0 &&
        stat(p.path().c_str(),&candidate)==0 && S_ISCHR(candidate.st_mode)) {
      ++nodes;
      if(engram_same_character_device(p.path().c_str(),path)) exact_node=true;
    }
  }
  if(controllers!=1 || nodes!=1) {
    auto sysdev=fs::path("/sys/dev/char")/(std::to_string(major(info.st_rdev))+":"+std::to_string(minor(info.st_rdev)))/"device";
    auto pci_device=fs::path("/sys/bus/pci/devices")/bdf;
    require(engram_same_directory(sysdev.c_str(),pci_device.c_str()),
            "multi-controller helper needs verified PCI parent; apply helper-parent.patch before installing");
  } else require(exact_node,"character device does not identify the sole controller");
  require_identity_domain(bdf);
}
__global__ void make_reads(Read* out, const uint64_t* blocks, uint32_t n, uint64_t first, const uint64_t* prps) {
  uint32_t i = threadIdx.x;
  if (i < n) {
    uint64_t block = blocks[i];
    out[i] = {block > (UINT64_MAX - first) / 2 ? UINT64_MAX : first + block * 2, prps[i]};
  }
}
__global__ void compact_payload(const unsigned char* input, unsigned char* output, const Result* result, uint32_t n) {
  if (result->error || result->completions != n || blockIdx.x >= n) return;
  auto src = reinterpret_cast<const uint32_t*>(input + blockIdx.x * 4096);
  auto dst = reinterpret_cast<uint32_t*>(output + blockIdx.x * 1024);
  uint32_t word;
  // Bypass stale L1 payload lines; this is NOT a substitute for owner-ordered
  // GPUDirect writes / correct PCIe ordering, which are required before open.
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(word) : "l"(src + threadIdx.x) : "memory");
  dst[threadIdx.x] = word;
}
}
extern "C" const char* eg_nvme_broker_error() { return last_error; }
extern "C" const char* eg_nvme_broker_stage() { return binding_stage; }
extern "C" int eg_nvme_broker_reset_attempted() { return binding_reset_attempted?1:0; }
static void* open_binding(const char* library, const char* path, const char* bdf, const char* ack,
 const char* serial, int device, uint32_t nsid, uint64_t first, uint64_t count,
 int owner_fd=-1,uint32_t qid=1,uint64_t owner_mdts=0,bool host_diagnostic=false,bool peer_diagnostic=false,bool peer_runtime=false,uint32_t requested_queue_pairs=1,bool portable_mmio=false,bool streaming=false,unsigned stream_qd=32,unsigned stream_batch=8,unsigned profile_capacity=0,Broker* bar_owner=nullptr) {
  Broker* b = nullptr;
  binding_stage="validate_target";binding_reset_attempted=false;last_error[0]='\0';
  try {
    if constexpr(EG_NATIVE_QD_STUDY==1)require(!streaming || stream_qd<=256,"compact staging requires at most 256 credits");
    require(!streaming || (owner_fd>=0 && stream_qd>=1 && stream_qd<=512 && stream_batch>=1 && stream_batch<=32 && profile_capacity<=65536),"invalid managed streaming geometry");
    require(!streaming || size_t(stream_qd)*stream_slot_stride<=stream_pool_bytes,
            "active native DMA slots exceed mapped pool");
    validate_target(path, bdf, ack);
    binding_stage="cuda_device_and_identity_domain";
    ck(cudaSetDevice(device));
    char gpu_bdf[32]{}; ck(cudaDeviceGetPCIBusId(gpu_bdf, sizeof(gpu_bdf), device));
    std::string gpu_bus=engram_normalize_pci_bdf(gpu_bdf);
    require_identity_domain(gpu_bus);
    binding_stage="visibility_capability";
    int supported = 0, ordering = 0, flush_options=0;
    ck(cudaDeviceGetAttribute(&supported, cudaDevAttrGPUDirectRDMASupported, device));
    ck(cudaDeviceGetAttribute(&ordering, cudaDevAttrGPUDirectRDMAWritesOrdering, device));
    require(cuDeviceGetAttribute(&flush_options,CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS,device)==CUDA_SUCCESS,
            "cannot query GPUDirect write visibility capabilities");
    bool flush=ordering<cudaGPUDirectRDMAWritesOrderingOwner;
    auto visibility=engram_native_visibility(supported,ordering,flush_options,host_diagnostic,peer_diagnostic,peer_runtime);
    require(streaming ? supported!=0 : visibility!=EngramNativeVisibility::unsupported,
            host_diagnostic ? "explicit native host diagnostic requires Host flush support" :
            "GPU-only native requires owner ordering or stream-MemOp flush; Host-only capability needs a separate diagnostic API");
    require(nsid && nsid != UINT32_MAX && count >= 2 && first <= UINT64_MAX - count, "invalid authorized namespace window");
    b = new Broker(library); b->device = device; b->reset_ack = ack; b->flush_remote_writes=flush;
    binding_stage="gpu_bar1_aperture";
    // This provider requires identity DMA domains on the measured PCIe path.
    // Validate returned peer pages before publishing addresses to the SSD.
    std::ifstream resources(std::filesystem::path("/sys/bus/pci/devices")/gpu_bus/"resource");
    std::string bar0,bar1;require(bool(std::getline(resources,bar0)) && bool(std::getline(resources,bar1)),"GPU BAR resources unavailable");
    std::istringstream aperture(bar1);uint64_t bar_flags=0;
    require(bool(aperture>>std::hex>>b->gpu_bar1_first>>b->gpu_bar1_last>>bar_flags) &&
            b->gpu_bar1_first && b->gpu_bar1_last>=b->gpu_bar1_first,"GPU BAR1 aperture unavailable");
    b->streaming=streaming;b->stream_qd=stream_qd;b->stream_batch=stream_batch;
    b->stream_profile.capacity=profile_capacity;
    b->host_flush_diagnostic=host_diagnostic;
    b->peer_read_diagnostic=peer_diagnostic;
    b->peer_read_runtime=peer_runtime;
    b->owner_fd=owner_fd; b->owner_qid=qid;
    binding_stage="controller_map";
    b->fd = open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    require(b->fd >= 0 && (owner_fd>=0 || flock(b->fd, LOCK_EX | LOCK_NB) == 0), "controller already owned or unavailable");
    require(b->api.nvm_ctrl_init_(&b->ctrl, b->fd) == 0, "libnvm controller mapping failed");
    binding_stage="controller_geometry";
    validate_controller_geometry(*b);
    if(owner_fd<0) {
    binding_stage="admin_host_dma_map";
    host_page(*b, &b->aq_mem, &b->aq_dma, 12288);
    // Authorized initialization starts here; later geometry correction/shutdown
    // may disable the SAME exclusively owned controller, never another target.
    b->hazard = true; b->reset_started = true;
    binding_stage="admin_controller_reset";binding_reset_attempted=true;
    require(b->api.nvm_aq_create_(&b->aq, b->ctrl, b->aq_dma) == 0, "controller reset/admin setup failed; retain DMA mappings");
    correct_admin_geometry(*b);
    binding_stage="identify_controller";
    nvm_ctrl_info info{}; nvm_ns_info ns{};
    require(b->api.nvm_admin_ctrl_info_(b->aq, &info, static_cast<char*>(b->aq_mem) + 8192, b->aq_dma->ioaddrs[2]) == 0,
            "Identify Controller failed; retain mappings");
    std::string actual_serial(info.serial_no, 20);
    actual_serial.erase(actual_serial.find_last_not_of(' ') + 1);
    require(actual_serial == serial && std::strlen(serial) > 0, "controller serial mismatch after authorized BDF reset");
    unsigned mdts=static_cast<unsigned char*>(b->aq_mem)[8192+77];
    b->max_read_bytes=mdts==0 || mdts>=51 ? UINT64_MAX : 4096ull<<mdts;
    binding_stage="identify_namespace";
    require(b->api.nvm_admin_ns_info_(b->aq, &ns, nsid, static_cast<char*>(b->aq_mem) + 8192, b->aq_dma->ioaddrs[2]) == 0,
            "Identify Namespace failed");
    require(ns.lba_data_size == 512 && ns.metadata_size == 0 && first < ns.size && count <= ns.size - first,
            "V1 requires 512B LBAs/no metadata and an in-bounds data window");
    } else {
      require(qid>0 && qid<65536 && owner_mdts>=8192,"invalid managed queue ticket");
      b->max_read_bytes=owner_mdts;
    }
    // Both actual IO queues always reside in HBM. AQ stays on the CPU only
    // for initialization/admin operations, including the controller owner.
    binding_stage="hbm_sq_peer_map";gpu_queue_page(*b,&b->sq_allocation,&b->sq_mem,&b->sq_dma);
    binding_stage="hbm_cq_peer_map";gpu_queue_page(*b,&b->cq_allocation,&b->cq_mem,&b->cq_dma);
    require(engram_dma_pages_disjoint(b->sq_dma->ioaddrs,16,b->cq_dma->ioaddrs,16),"GPU SQ and CQ DMA mappings alias");
    b->q.sq=static_cast<Command*>(b->sq_mem);b->q.cq=static_cast<Completion*>(b->cq_mem);
    binding_stage="create_io_queues";
    if(owner_fd<0) {
      require(requested_queue_pairs>=1 && requested_queue_pairs<=32,"invalid requested queue count");
      uint32_t count_minus_one=requested_queue_pairs-1;
      uint32_t granted=b->rpc(0x09,0,7,count_minus_one|(count_minus_one<<16));
      require((granted&65535)>=count_minus_one && (granted>>16)>=count_minus_one,
              "controller granted fewer IO queues than requested");
    }
    unsigned entries=streaming?1024:64;
    require(b->ctrl->max_entries>=entries,"controller queue capacity insufficient");
    if(streaming) for(unsigned i=1;i<16;++i)
      require(b->sq_dma->ioaddrs[i]==b->sq_dma->ioaddrs[0]+4096ull*i && b->cq_dma->ioaddrs[i]==b->cq_dma->ioaddrs[0]+4096ull*i,"streaming PC queues require contiguous peer pages");
    b->rpc(0x05, b->cq_dma->ioaddrs[0], ((entries-1) << 16) | qid, 1); b->cq_created = true;
    b->rpc(0x01, b->sq_dma->ioaddrs[0], ((entries-1) << 16) | qid, (qid << 16) | 1); b->sq_created = true;
    binding_stage="gpu_mmio_map";
    void* mmio=nullptr;
    if(bar_owner){
      require(bar_owner->bar_registered && bar_owner->device==device && bar_owner->streaming &&
              !bar_owner->hazard && bar_owner->reset_ack==ack && bar_owner->q.qid!=qid &&
              bar_owner->ctrl->dstrd==b->ctrl->dstrd && bar_owner->ctrl->mm_size==b->ctrl->mm_size,
              "secondary queue BAR owner mismatch");
      mmio=reinterpret_cast<char*>(bar_owner->q.sq_db)-doorbell_offset(bar_owner->q.qid,b->ctrl->dstrd,false);
    }else{
      ck(cudaHostRegister(const_cast<void*>(b->ctrl->mm_ptr),b->ctrl->mm_size,cudaHostRegisterIoMemory | cudaHostRegisterMapped | (portable_mmio?cudaHostRegisterPortable:0)));
      b->bar_registered=true;
      ck(cudaHostGetDevicePointer(&mmio,const_cast<void*>(b->ctrl->mm_ptr),0));
    }
    uint64_t sdb = doorbell_offset(qid, b->ctrl->dstrd, false), cdb = doorbell_offset(qid, b->ctrl->dstrd, true);
    require(cdb + 4 <= b->ctrl->mm_size, "BAR mapping does not cover selected doorbells");
    b->q.sq_db = reinterpret_cast<uint32_t*>(static_cast<char*>(mmio) + sdb);
    b->q.cq_db = reinterpret_cast<uint32_t*>(static_cast<char*>(mmio) + cdb);
    binding_stage="payload_peer_map";
    const size_t payload_bytes=streaming?stream_pool_bytes:262144;
    const unsigned payload_pages=unsigned(payload_bytes/4096);
    ck(cudaMalloc(&b->allocation, payload_bytes + 65536));
    b->payload = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(b->allocation) + 65535) & ~uintptr_t(65535));
    unsigned int sync = 1;
    require(cuPointerSetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, reinterpret_cast<CUdeviceptr>(b->payload)) == CUDA_SUCCESS,
            "SYNC_MEMOPS setup failed");
    require(b->api.nvm_dma_map_device_(&b->payload_dma, b->ctrl, b->payload, payload_bytes) == 0, "GPU peer DMA mapping failed");
    require(b->payload_dma && engram_dma_covers(b->payload_dma->page_size, b->payload_dma->n_ioaddrs,
            b->payload_dma->ioaddrs, payload_bytes), "incomplete or invalid GPU DMA address geometry");
    require(engram_dma_within_aperture(b->gpu_bar1_first,b->gpu_bar1_last,b->payload_dma->page_size,
                b->payload_dma->n_ioaddrs,b->payload_dma->ioaddrs,payload_bytes),"GPU payload DMA mapping outside owner BAR1 aperture");
    require(engram_dma_pages_disjoint(b->payload_dma->ioaddrs,payload_pages,b->sq_dma->ioaddrs,16) &&
            engram_dma_pages_disjoint(b->payload_dma->ioaddrs,payload_pages,b->cq_dma->ioaddrs,16),"GPU payload DMA aliases queue memory");
    b->payload_map_bytes=payload_bytes;
    if(peer_diagnostic || peer_runtime) {
      binding_stage="ordering_scratch_peer_map";
      gpu_queue_page(*b,&b->ordering_allocation,&b->ordering_mem,&b->ordering_dma);
      require(engram_dma_pages_disjoint(b->ordering_dma->ioaddrs,16,b->payload_dma->ioaddrs,64) &&
              engram_dma_pages_disjoint(b->ordering_dma->ioaddrs,16,b->sq_dma->ioaddrs,16) &&
              engram_dma_pages_disjoint(b->ordering_dma->ioaddrs,16,b->cq_dma->ioaddrs,16),
              "ordering scratch aliases payload or queue DMA");
    }
    binding_stage="gpu_queue_state_and_events";
    ck(cudaMalloc(&b->prps, payload_pages * sizeof(uint64_t)));
    ck(cudaMemcpy(b->prps, b->payload_dma->ioaddrs, payload_pages * sizeof(uint64_t), cudaMemcpyHostToDevice));
    ck(cudaMalloc(&b->reads, 64 * sizeof(Read))); ck(cudaMalloc(&b->result, sizeof(Result)));
    ck(cudaMalloc(&b->compact, 64 * 1024));
    ck(cudaMalloc(&b->q.state, sizeof(State)));
    if(b->peer_read_diagnostic) {
      ck(cudaMalloc(&b->q.failure_trace,sizeof(FailureTrace)));
      ck(cudaMemset(b->q.failure_trace,0,sizeof(FailureTrace)));
    }
    State state{}; ck(cudaMemcpy(b->q.state, &state, sizeof(state), cudaMemcpyHostToDevice));
    b->q.depth = entries; b->q.qid = qid; b->q.limits = {first, count, nsid, 512, 4096};
    ck(cudaEventCreateWithFlags(&b->consumed, cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&b->issued, cudaEventDisableTiming));
    b->hazard = false;
    binding_stage="ready";
    return b;
  } catch (const std::exception& e) {
    std::string original=std::string("[stage=")+binding_stage+"] "+e.what();
    try { if (b) cleanup(b); }
    catch (const std::exception& stop) {
      original += std::string("; FATAL: mappings retained; keep process alive and externally quiesce controller: ") + stop.what();
    }
    std::snprintf(last_error, sizeof(last_error), "%s", original.c_str());
    return nullptr;
  }
}
extern "C" void* eg_nvme_open_managed_stream(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count,int fd,uint32_t qid,uint64_t mdts,
 unsigned qd,unsigned batch,unsigned profile_capacity) {
 return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,fd,qid,mdts,false,false,false,1,false,true,qd,batch,profile_capacity);
}
extern "C" void* eg_nvme_open_managed_sibling(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count,int fd,uint32_t qid,uint64_t mdts,
 unsigned qd,unsigned batch,unsigned profile_capacity,void* primary) {
 return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,fd,qid,mdts,false,false,false,1,false,true,qd,batch,profile_capacity,static_cast<Broker*>(primary));
}
extern "C" void* eg_nvme_open(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count) {
  return open_binding(library,path,bdf,ack,serial,device,nsid,first,count);
}
extern "C" void* eg_nvme_open_managed(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count,int fd,uint32_t qid,uint64_t mdts) {
  return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,fd,qid,mdts);
}
// Explicitly selected GPU peer-read protocol; existing openers retain their gates.
extern "C" void* eg_nvme_open_peer_read(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count) {
  return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,-1,1,0,false,false,true);
}
extern "C" void* eg_nvme_open_managed_peer_read(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count,int fd,uint32_t qid,uint64_t mdts) {
  return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,fd,qid,mdts,false,false,true);
}
// Standalone, explicitly host-assisted qualification only. Not used by model
// runtime/default openers, managed workers, V2 or CUDA Graph execution.
extern "C" void* eg_nvme_open_host_diagnostic(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count) {
  return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,-1,1,0,true);
}
// Explicit qualification only: does not enable this unqualified protocol for
// existing production/model openers or managed workers.
extern "C" void* eg_nvme_open_peer_read_diagnostic(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,int device,uint32_t nsid,uint64_t first,uint64_t count) {
  return open_binding(library,path,bdf,ack,serial,device,nsid,first,count,-1,1,0,false,true);
}
extern "C" void* eg_nvme_owner_open(const char* library,const char* path,const char* bdf,const char* ack,
 const char* serial,uint32_t nsid,uint64_t first,uint64_t count,uint32_t queues,uint64_t* mdts) {
  Broker* b=nullptr;
  try {
    require(queues>0 && queues<65536 && mdts && nsid && nsid!=UINT32_MAX && count>=2 && first<=UINT64_MAX-count,
            "invalid owner queues/namespace window");
    validate_target(path,bdf,ack);
    b=new Broker(library); b->reset_ack=ack;
    b->fd=open(path,O_RDWR|O_NONBLOCK|O_CLOEXEC);
    require(b->fd>=0 && flock(b->fd,LOCK_EX|LOCK_NB)==0,"controller already owned");
    require(b->api.nvm_ctrl_init_(&b->ctrl,b->fd)==0,"owner controller map failed");
    validate_controller_geometry(*b);
    host_page(*b,&b->aq_mem,&b->aq_dma,12288);
    b->reset_started=true;
    require(b->api.nvm_aq_create_(&b->aq,b->ctrl,b->aq_dma)==0,"owner admin initialization failed");
    correct_admin_geometry(*b);
    nvm_ctrl_info info{}; nvm_ns_info ns{};
    require(b->api.nvm_admin_ctrl_info_(b->aq,&info,static_cast<char*>(b->aq_mem)+8192,b->aq_dma->ioaddrs[2])==0,"owner Identify failed");
    std::string actual(info.serial_no,20); actual.erase(actual.find_last_not_of(' ')+1);
    require(actual==serial && std::strlen(serial)>0,"owner serial mismatch");
    unsigned exponent=static_cast<unsigned char*>(b->aq_mem)[8192+77];
    b->max_read_bytes=exponent==0 || exponent>=51?UINT64_MAX:4096ull<<exponent;
    require(b->max_read_bytes>=8192,"owner MDTS too small");
    require(b->api.nvm_admin_ns_info_(b->aq,&ns,nsid,static_cast<char*>(b->aq_mem)+8192,b->aq_dma->ioaddrs[2])==0,"owner namespace Identify failed");
    require(ns.lba_data_size==512 && ns.metadata_size==0 && first<ns.size && count<=ns.size-first,"owner namespace geometry/window mismatch");
    uint32_t allocated=b->rpc(9,0,7,((queues-1)<<16)|(queues-1));
    require((allocated&65535u)+1>=queues && (allocated>>16)+1>=queues,"controller cannot supply requested SQ/CQ count");
    b->q.limits={first,count,nsid,512,4096}; *mdts=b->max_read_bytes;
    return b;
  } catch(const std::exception& e) {
    std::string message=e.what();
    try { if(b) cleanup(b); } catch(const std::exception& x) { message+="; retain owner mappings: "; message+=x.what(); }
    std::snprintf(last_error,sizeof(last_error),"%s",message.c_str()); return nullptr;
  }
}
extern "C" int eg_nvme_owner_rpc(void* handle,uint32_t opcode,uint64_t prp,uint32_t dw10,uint32_t dw11) {
  try {
    auto* b=static_cast<Broker*>(handle);
    require(b && !b->hazard && (opcode==0 || opcode==1 || opcode==4 || opcode==5),"invalid owner queue operation");
    b->rpc(opcode,prp,dw10,dw11); return 0;
  } catch(const std::exception& e) { std::snprintf(last_error,sizeof(last_error),"%s",e.what()); return -1; }
}
extern "C" int eg_nvme_owner_close(void* handle) {
  try { require(handle,"invalid owner"); cleanup(static_cast<Broker*>(handle)); return 0; }
  catch(const std::exception& e) { std::snprintf(last_error,sizeof(last_error),"%s",e.what()); return -1; }
}
extern "C" int eg_nvme_enqueue(void* handle, const uint64_t* device_blocks, uint32_t n,
 void* stream, void** payload, void** result) {
  auto* b = static_cast<Broker*>(handle);
  bool started = false;
  try {
    require(b && !b->v2 && !b->hazard && n > 0 && n < 64 && device_blocks, "invalid or poisoned native handle/batch");
    ck(cudaSetDevice(b->device));
    if (b->busy) {
      require(b->released && cudaEventQuery(b->consumed) == cudaSuccess, "native payload lease still in use");
      b->busy = false;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if(b->host_flush_diagnostic || b->peer_read_diagnostic) {
      cudaStreamCaptureStatus capture{}; ck(cudaStreamIsCapturing(s,&capture));
      require(capture==cudaStreamCaptureStatusNone,"qualification diagnostics cannot run in CUDA Graph capture");
      // A missed peer write must not pass by observing allocator leftovers.
      ck(cudaMemsetAsync(b->payload,0xa5,262144,s));
      ck(cudaMemsetAsync(b->compact,0x5a,64*1024,s));
      if(b->q.failure_trace)ck(cudaMemsetAsync(b->q.failure_trace,0,sizeof(FailureTrace),s));
    }
    started = true;
    make_reads<<<1, 64, 0, s>>>(b->reads, device_blocks, n, b->q.limits.first_lba, b->prps);
    ck(cudaGetLastError()); b->busy = true; b->released = b->borrowed = false;
    ck(eg_nvme_launch(b->q, b->reads, n, 20000000000ull, b->result, s));
    auto consume=[&] {
      compact_payload<<<n, 256, 0, s>>>(b->payload, b->compact, b->result, n); ck(cudaGetLastError());
    };
    if(b->host_flush_diagnostic) {
      auto drain_start=std::chrono::steady_clock::now();
      engram_native_host_visibility([&] {
        ck(cudaStreamSynchronize(s));
        Result completion{}; ck(cudaMemcpy(&completion,b->result,sizeof(completion),cudaMemcpyDeviceToHost));
        require(completion.error==0 && completion.completions==n,
                "Host diagnostic requires a fully completed successful NVMe wave before flush/consumption");
        b->host_diagnostic_drain_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-drain_start).count();
      },[&] {
        auto flush_start=std::chrono::steady_clock::now();
        ++b->explicit_host_flush_calls;
        require(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                    CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER)==CUDA_SUCCESS,
                "explicit native Host flush failed; payload consumer not submitted");
        b->host_diagnostic_flush_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-flush_start).count();
      },consume);
    } else {
      payload_visibility(*b,s);
      consume();
    }
    ck(cudaEventRecord(b->issued, s));
    *payload = b->compact; *result = b->result;
    // Compact output stride is 1024. Consumers MUST gate on result->error==0.
    return 0;
  } catch (const std::exception& e) {
    if (started && b) b->hazard = true;
    std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return -1;
  }
}
extern "C" int eg_nvme_wait_ready(void* handle, void* stream) {
  auto* b = static_cast<Broker*>(handle);
  try {
    require(b && b->busy && !b->borrowed && !b->released && !b->hazard, "invalid native IO dependency"); ck(cudaSetDevice(b->device));
    b->consumer = reinterpret_cast<cudaStream_t>(stream);
    ck(cudaStreamWaitEvent(b->consumer, b->issued, 0)); b->borrowed = true; return 0;
  } catch (const std::exception& e) { std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return -1; }
}
extern "C" int eg_nvme_release_after(void* handle, void* stream) {
  auto* b = static_cast<Broker*>(handle);
  try {
    require(b && b->busy && b->borrowed && !b->released && b->consumer == reinterpret_cast<cudaStream_t>(stream), "invalid native lease release/consumer stream"); ck(cudaSetDevice(b->device));
    require(!b->hazard, "cannot retire a native binding with uncertain IO ownership");
    ck(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), b->issued, 0));
    ck(cudaEventRecord(b->consumed, reinterpret_cast<cudaStream_t>(stream))); b->released = true; return 0;
  } catch (const std::exception& e) { std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return -1; }
}
// Explicit close is refused on poison/timeout, even after the GPU kernel exits.
extern "C" int eg_nvme_close(void* handle) {
  auto* b = static_cast<Broker*>(handle);
  try {
    require(b && !b->hazard, "invalid/uncertain native binding"); ck(cudaSetDevice(b->device));
    require(!b->busy || (b->released && cudaEventQuery(b->consumed) == cudaSuccess), "native lease not retired");
    if(b->v2_submitted) ck(cudaEventSynchronize(b->issued)); // Shutdown only.
    State state{}; ck(cudaMemcpy(&state, b->q.state, sizeof(state), cudaMemcpyDeviceToHost));
    require(!state.poisoned, "outstanding controller DMA uncertain; quiesce controller before unmapping");
    cleanup(b); // Disable and observe RDY=0 BEFORE releasing any admin/data DMA memory.
    return 0;
  } catch (const std::exception& e) { std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return -1; }
}
// Explicit recovery after a GPU-reported NVMe timeout/protocol poison. It is not
// legal to unmap just because the poll kernel exited: disable first, wait RDY=0.
extern "C" int eg_nvme_quiesce_close(void* handle, const char* reset_ack) {
  auto* b = static_cast<Broker*>(handle);
  try {
    require(b && !b->hazard && b->reset_ack == reset_ack, "explicit acknowledgement required; uncertain CUDA submissions cannot be recovered here");
    ck(cudaSetDevice(b->device));
    require(!b->busy || (b->released && cudaEventQuery(b->consumed) == cudaSuccess), "GPU/consumer still active; cannot quiesce binding");
    if(b->v2_submitted) ck(cudaEventSynchronize(b->issued));
    cleanup(b); return 0;
  } catch (const std::exception& e) { std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return -1; }
}

namespace {
__global__ void native_v2_reads(EgV2View v,int begin,int disk,const uint64_t* prps,
                                VariableRead* reads,int* slots,int* count) {
  if(threadIdx.x) return;
  *count=0;
  if(*v.error) return;
  int total=*v.read_count;
  if(total<0 || total>v.capacity) { atomicCAS(v.error,0,201); return; }
  for(int i=0;i<v.wave_size && begin+i<total;++i) if(v.disks[begin+i]==disk) {
    int k=(*count)++;
    unsigned n=v.sector_counts[begin+i];
    reads[k]={v.lbas[begin+i],prps[k*2],n>8?prps[k*2+1]:0,n};
    slots[k]=i;
  }
}
__global__ void native_v2_status(const Result* result,const int* count,int* error) {
  if(!threadIdx.x && !*error) {
    if(result->error) atomicCAS(error,0,210+int(result->error));
    else if(result->completions!=unsigned(*count)) atomicCAS(error,0,220);
  }
}
__global__ void native_v2_copy(EgV2View v,const unsigned char* payload,const int* count,
                               const VariableRead* reads,const int* slots) {
  if(int(blockIdx.x)>=*count || *v.error) return;
  const uint64_t* source=reinterpret_cast<const uint64_t*>(payload+size_t(blockIdx.x)*8192);
  uint64_t* out=reinterpret_cast<uint64_t*>(v.staging+size_t(slots[blockIdx.x])*v.staging_stride);
  for(unsigned word=threadIdx.x;word<reads[blockIdx.x].sector_count*64;word+=blockDim.x) {
    uint64_t value;
    asm volatile("ld.global.cg.u64 %0, [%1];":"=l"(value):"l"(source+word):"memory");
    out[word]=value;
  }
}
}
extern "C" int eg_nvme_v2_enable(void* handle) {
  auto* b=static_cast<Broker*>(handle);
  try {
    require(b && !b->hazard && !b->busy && !b->v2,"native V2 enable requires an idle new binding");
    require(!b->host_flush_diagnostic,"Host-assisted diagnostic is excluded from V2/Graph GPU-only execution");
    require(!b->peer_read_diagnostic,"peer-read protocol must pass standalone qualification before V2/Graph enablement");
    require(b->max_read_bytes>=8192,"controller MDTS is too small for V2's maximum READ");
    ck(cudaSetDevice(b->device));
    if(b->streaming) {
      ck(cudaMalloc(&b->stream_totals,sizeof(engram::model_stream::Totals)));
      ck(cudaMemset(b->stream_totals,0,sizeof(engram::model_stream::Totals)));
      if(b->stream_profile.capacity) {
        ck(cudaMalloc(&b->stream_profile.records,b->stream_profile.capacity*sizeof(engram::model_stream::Record)));
        ck(cudaMalloc(&b->stream_profile.count,sizeof(uint64_t)));
        ck(cudaMemset(b->stream_profile.count,0,sizeof(uint64_t)));
      }
      b->v2=true;return 0;
    }
    ck(cudaMalloc(&b->variable_reads,32*sizeof(VariableRead)));
    ck(cudaMalloc(&b->variable_count,sizeof(int)));
    ck(cudaMalloc(&b->variable_slots,32*sizeof(int)));
    b->v2=true; return 0;
  } catch(const std::exception& e) { std::snprintf(last_error,sizeof(last_error),"%s",e.what()); return -1; }
}
extern "C" int eg_nvme_v2_stream(void* handle,const EgV2StreamView* view,void* stream) {
 auto* b=static_cast<Broker*>(handle);bool started=false;
 try {
  require(b && b->streaming && b->v2 && !b->hazard && view,"invalid streaming binding");
  ck(cudaSetDevice(b->device));auto s=static_cast<cudaStream_t>(stream);
  require(!b->v2_submitted || b->v2_stream==s,"streaming queue requires serialized stream");
  b->v2_stream=s;b->v2_submitted=true;started=true;
  engram::model_stream::consume<true><<<1,32,0,s>>>(b->q,b->payload,b->prps,*view,b->stream_qd,b->stream_batch,20000000000ull,b->stream_totals,b->stream_profile);
  ck(cudaGetLastError());cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(s,&capture));
  ck(cudaEventRecordWithFlags(b->issued,s,capture==cudaStreamCaptureStatusActive?cudaEventRecordExternal:0));return 0;
 } catch(const std::exception& e){if(started)b->hazard=true;std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_v3_stream(void* handle,const EgV2StreamView* view,int record_bytes,void* stream) {
 auto* b=static_cast<Broker*>(handle);bool started=false;
 try {
  require(b && b->streaming && b->v2 && !b->hazard && view,"invalid streaming binding");
  require(record_bytes==192||record_bytes==160||record_bytes==256||record_bytes==264||record_bytes==320,"invalid record width");
  ck(cudaSetDevice(b->device));auto s=static_cast<cudaStream_t>(stream);
  require(!b->v2_submitted || b->v2_stream==s,"streaming queue requires serialized stream");
  b->v2_stream=s;b->v2_submitted=true;started=true;
  engram::model_stream::consume<true><<<1,32,0,s>>>(b->q,b->payload,b->prps,*view,b->stream_qd,b->stream_batch,20000000000ull,b->stream_totals,b->stream_profile,unsigned(record_bytes));
  ck(cudaGetLastError());cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(s,&capture));
  ck(cudaEventRecordWithFlags(b->issued,s,capture==cudaStreamCaptureStatusActive?cudaEventRecordExternal:0));return 0;
 } catch(const std::exception& e){if(started)b->hazard=true;std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_exclusive_sm(void* handle) {
 auto* b=static_cast<Broker*>(handle);
 try {
   require(b && b->streaming && !b->v2_submitted,"SM placement requires an idle streaming queue");
   ck(cudaSetDevice(b->device));
   b->exclusive_smem=placement(engram::model_stream::consume_partitioned<true>,b->device,true).dynamic_bytes;
   return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_topology_enable(void* handle,unsigned* qid) {
 auto* b=static_cast<Broker*>(handle);
 try {
   require(b && b->streaming && b->v2 && qid && b->stream_profile.capacity && !b->stream_profile.smids,
           "topology profiling requires a fresh streaming queue");
   ck(cudaSetDevice(b->device));
   if constexpr(EG_NATIVE_QD_STUDY==4)
     ck(cudaMalloc(&b->stream_profile.loops,b->stream_profile.capacity*sizeof(engram::model_stream::LoopStats)));
   if constexpr(EG_NATIVE_QD_STUDY==6)
     ck(cudaMalloc(&b->stream_profile.trace,b->stream_profile.capacity*sizeof(engram::model_stream::ProgressTrace)));
   ck(cudaMalloc(&b->stream_profile.smids,b->stream_profile.capacity*sizeof(uint32_t)));
   *qid=b->q.qid;
   return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_stream_pool_info(void* handle,uint64_t* fields,unsigned count) {
 auto* b=static_cast<Broker*>(handle);
 try{
   require(b && b->streaming && b->payload_dma && b->payload_map_bytes && fields && count==6,
           "invalid native pool query");
   fields[0]=b->payload_map_bytes; fields[1]=b->payload_dma->n_ioaddrs;
   fields[2]=b->payload_dma->page_size;
   fields[3]=EG_NATIVE_QD_STUDY==1 ? 512u : stream_slot_stride;
   fields[4]=b->stream_qd; fields[5]=b->q.depth;
   return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_qd_variant(){return EG_NATIVE_QD_STUDY;}
extern "C" int eg_nvme_progress_trace(void* handle,unsigned index,uint64_t* out,unsigned words){
 auto* b=static_cast<Broker*>(handle);
 using Trace=engram::model_stream::ProgressTrace;
 static_assert(sizeof(Trace)==(32*6+4)*sizeof(uint64_t));
 try{
   require(b && b->stream_profile.trace && index<b->stream_profile.capacity && out &&
           words==sizeof(Trace)/sizeof(uint64_t),"invalid progress trace query");
   ck(cudaSetDevice(b->device));
   if(b->v2_submitted)ck(cudaEventSynchronize(b->issued));
   ck(cudaMemcpy(out,b->stream_profile.trace+index,sizeof(Trace),cudaMemcpyDeviceToHost));
   return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_qd_loops(void* handle,uint64_t* output,unsigned count,unsigned fields){
 auto* b=static_cast<Broker*>(handle);
 using Stats=engram::model_stream::LoopStats;
 static_assert(sizeof(Stats)==10*sizeof(uint64_t));
 try{
   require(b && b->stream_profile.loops && count<=b->stream_profile.capacity &&
           fields==10 && output,"invalid loop stats request");
   ck(cudaSetDevice(b->device));
   if(b->v2_submitted)ck(cudaEventSynchronize(b->issued));
   if(count)ck(cudaMemcpy(output,b->stream_profile.loops,count*sizeof(Stats),cudaMemcpyDeviceToHost));
   return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_topology_smids(void* handle,unsigned* output,unsigned count) {
 auto* b=static_cast<Broker*>(handle);
 try {
   require(b && b->stream_profile.smids && count<=b->stream_profile.capacity,"invalid SM sample count");
   ck(cudaSetDevice(b->device));
   if(b->v2_submitted)ck(cudaEventSynchronize(b->issued));
   if(count)ck(cudaMemcpy(output,b->stream_profile.smids,count*sizeof(uint32_t),cudaMemcpyDeviceToHost));
   return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_stream_topology(void* primary,void* secondary,const EgV2StreamView* view,int width,void* stream) {
 auto* a=static_cast<Broker*>(primary);
 auto* b=static_cast<Broker*>(secondary);
 auto s=static_cast<cudaStream_t>(stream);bool started=false;
 try {
   require(a && view && s && (width==192||width==160||width==256||width==320) && (!b||b!=a),"invalid topology view");
   ck(cudaSetDevice(a->device));
   for(auto* p:{a,b})if(p){
     require(p->device==a->device && p->streaming && p->v2 && !p->hazard && p->stream_profile.smids &&
             p->stream_batch==a->stream_batch && p->stream_qd==a->stream_qd &&
             (!p->v2_submitted||p->v2_stream==s),"incompatible topology queue");
   }
   require(!b||b->q.qid!=a->q.qid,"duplicate QID");
   require(!a->exclusive_smem || (b && b->exclusive_smem==a->exclusive_smem), "exclusive SM placement needs two queues");
   auto descriptor=[](Broker* p)->engram::model_stream::Lane{
     return {p->q,p->payload,p->prps,p->stream_totals,p->stream_profile};
   };
   for(auto* p:{a,b})if(p){p->v2_stream=s;p->v2_submitted=true;}
   started=true;
   engram::model_stream::consume_partitioned<true><<<b?2:1,32,a->exclusive_smem,s>>>(
       descriptor(a),descriptor(b?b:a),*view,a->stream_qd,a->stream_batch,20000000000ull,width);
   ck(cudaGetLastError());
   cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(s,&capture));
   for(auto* p:{a,b})if(p)ck(cudaEventRecordWithFlags(p->issued,s,capture==cudaStreamCaptureStatusActive?cudaEventRecordExternal:0));
   return 0;
 }catch(const std::exception& e){
   if(started){a->hazard=true;if(b)b->hazard=true;}
   std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;
 }
}
extern "C" int eg_nvme_stream_profile_reset(void* handle) {
 auto* b=static_cast<Broker*>(handle);
 try {
  require(b && b->streaming && b->v2 && !b->hazard,"invalid stream profile reset");
  ck(cudaSetDevice(b->device)); ck(cudaDeviceSynchronize());
  if(b->stream_profile.count)ck(cudaMemset(b->stream_profile.count,0,8));
  return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_stream_snapshot(void* handle,void* totals,void* records,uint64_t* count,unsigned capacity) {
 auto* b=static_cast<Broker*>(handle);
 try {
  require(b && b->streaming && b->v2 && !b->hazard && totals && count,"invalid stream snapshot");
  ck(cudaSetDevice(b->device));if(b->v2_submitted)ck(cudaEventSynchronize(b->issued));
  ck(cudaMemcpy(totals,b->stream_totals,sizeof(engram::model_stream::Totals),cudaMemcpyDeviceToHost));
  *count=0;if(b->stream_profile.capacity){ck(cudaMemcpy(count,b->stream_profile.count,8,cudaMemcpyDeviceToHost));
    unsigned n=unsigned(std::min<uint64_t>(*count,std::min(capacity,b->stream_profile.capacity)));
    if(n){require(records,"missing stream records output");ck(cudaMemcpy(records,b->stream_profile.records,n*sizeof(engram::model_stream::Record),cudaMemcpyDeviceToHost));}}
  return 0;
 }catch(const std::exception& e){std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_v2_wave(void* handle,const EgV2View* view,int begin,int disk,void* stream,int retries) {
  auto* b=static_cast<Broker*>(handle); bool started=false;
  try {
    require(b && !b->streaming && b->v2 && !b->hazard && view && view->wave_size>0 && view->wave_size<=32 &&
            begin>=0 && begin<view->capacity && begin%view->wave_size==0 &&
            view->staging_stride==8192 && disk>=0 && retries>=0 && retries<=3,"invalid native V2 wave");
    ck(cudaSetDevice(b->device)); auto s=static_cast<cudaStream_t>(stream);
    require(!b->v2_submitted || b->v2_stream==s,"native V2 queue requires one serialized stream");
    b->v2_stream=s; b->v2_submitted=true; started=true;
    native_v2_reads<<<1,32,0,s>>>(*view,begin,disk,b->prps,b->variable_reads,b->variable_slots,b->variable_count);
    ck(cudaGetLastError());
    ck(eg_nvme_variable_wave_launch(b->q,b->variable_reads,b->variable_count,view->error,
                                   32,0,32,20000000000ull,b->result,s,unsigned(retries)));
    payload_visibility(*b,s);
    native_v2_status<<<1,32,0,s>>>(b->result,b->variable_count,view->error);
    native_v2_copy<<<32,256,0,s>>>(*view,b->payload,b->variable_count,b->variable_reads,b->variable_slots);
    ck(cudaGetLastError());
    cudaStreamCaptureStatus capture{}; ck(cudaStreamIsCapturing(s,&capture));
    ck(cudaEventRecordWithFlags(b->issued,s,capture==cudaStreamCaptureStatusActive?cudaEventRecordExternal:0));
    // No CUDA wait/query, D2H result, CPU count, lease poll or worker here.
    return 0;
  } catch(const std::exception& e) {
    if(started && b) b->hazard=true;
    std::snprintf(last_error,sizeof(last_error),"%s",e.what()); return -1;
  }
}
extern "C" int eg_nvme_visibility_mode(void* handle,int* mode) {
  auto* b=static_cast<Broker*>(handle);
  if(!b || !mode) return -1;
  *mode=b->streaming?5:(b->peer_read_runtime?4:(b->peer_read_diagnostic?3:(b->host_flush_diagnostic?2:(b->flush_remote_writes?1:0)))); return 0;
}
extern "C" int eg_nvme_host_diagnostic_timing(void* handle,double* drain_us,double* flush_us) {
  auto* b=static_cast<Broker*>(handle);
  if(!b || !b->host_flush_diagnostic || b->hazard || !drain_us || !flush_us)return -1;
  *drain_us=b->host_diagnostic_drain_us;*flush_us=b->host_diagnostic_flush_us;return 0;
}
extern "C" int eg_nvme_queue_residency(void* handle,int* sq_hbm,int* cq_hbm) {
  auto* b=static_cast<Broker*>(handle);
  if(!b || !sq_hbm || !cq_hbm)return -1;
  CUmemorytype sq_type{},cq_type{};
  if(cuPointerGetAttribute(&sq_type,CU_POINTER_ATTRIBUTE_MEMORY_TYPE,reinterpret_cast<CUdeviceptr>(b->q.sq))!=CUDA_SUCCESS ||
     cuPointerGetAttribute(&cq_type,CU_POINTER_ATTRIBUTE_MEMORY_TYPE,reinterpret_cast<CUdeviceptr>(b->q.cq))!=CUDA_SUCCESS)return -1;
  *sq_hbm=b->sq_allocation && sq_type==CU_MEMORYTYPE_DEVICE;
  *cq_hbm=b->cq_allocation && cq_type==CU_MEMORYTYPE_DEVICE;return 0;
}
extern "C" int eg_nvme_peer_diagnostic_stats(void* handle,uint64_t* stats) {
  auto* b=static_cast<Broker*>(handle);
  try {
    require(b && (b->peer_read_diagnostic || b->peer_read_runtime) && !b->hazard && stats,"invalid peer diagnostic stats query");
    require(!b->busy || (b->released && cudaEventQuery(b->consumed)==cudaSuccess),"stats require retired IO wave");
    ck(cudaSetDevice(b->device));State state{};
    ck(cudaMemcpy(&state,b->q.state,sizeof(state),cudaMemcpyDeviceToHost));
    stats[0]=state.submitted;stats[1]=state.completed;stats[2]=state.poisoned;
    stats[3]=state.sq_tail;stats[4]=state.cq_head;stats[5]=state.phase;
    stats[6]=b->explicit_host_flush_calls;return 0;
  } catch(const std::exception& e) {std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_queue_dma_audit(void* handle,uint64_t* addresses) {
  auto* b=static_cast<Broker*>(handle);
  if(!b || !addresses || !b->sq_dma || !b->cq_dma || !b->payload_dma)return -1;
  addresses[0]=b->sq_dma->ioaddrs[0];addresses[1]=b->cq_dma->ioaddrs[0];
  addresses[2]=b->ordering_dma?b->ordering_dma->ioaddrs[0]:b->payload_dma->ioaddrs[63];addresses[3]=b->gpu_bar1_first;addresses[4]=b->gpu_bar1_last;return 0;
}

__global__ void peer_mmio_snapshot(const uint32_t* cc,const uint32_t* csts,uint32_t* out) {
 if(blockIdx.x || threadIdx.x)return;
 const uint32_t* registers[2]={cc,csts};
 for(unsigned i=0;i<2;++i) {
  uint32_t value;
  asm volatile("ld.relaxed.mmio.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(registers[i]) : "memory");
  out[i]=value;
 }
}
extern "C" int eg_nvme_peer_register_probe(void* handle,uint32_t* values) {
 auto* b=static_cast<Broker*>(handle);
 try {
  require(b && values && b->peer_read_diagnostic && !b->busy && !b->hazard,
          "MMIO control requires idle diagnostic binding");
  ck(cudaSetDevice(b->device));
  values[0]=*reg(*b,0x14);values[1]=*reg(*b,0x1c);
  auto* gpu_cc=reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(b->q.sq_db)-doorbell_offset(b->q.qid,b->ctrl->dstrd,false)+0x14);
  b->hazard=true;
  peer_mmio_snapshot<<<1,1>>>(gpu_cc,gpu_cc+2,reinterpret_cast<uint32_t*>(b->result));
  ck(cudaGetLastError());ck(cudaDeviceSynchronize());
  ck(cudaMemcpy(values+2,b->result,8,cudaMemcpyDeviceToHost));b->hazard=false;return 0;
 } catch(const std::exception& e) {std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
extern "C" int eg_nvme_peer_failure_snapshot(void* handle,EngramPeerSnapshot* out) {
 auto* b=static_cast<Broker*>(handle);
 try {
  require(b && out && b->peer_read_diagnostic && !b->hazard && b->busy && b->released &&
          cudaEventQuery(b->consumed)==cudaSuccess,"snapshot requires retired diagnostic wave");
  ck(cudaSetDevice(b->device));State state{};
  ck(cudaMemcpy(&state,b->q.state,sizeof(state),cudaMemcpyDeviceToHost));
  require(state.poisoned,"snapshot allowed only after failed GPU IO; never normal-path coordination");
  b->hazard=true; // Any subsequent CUDA failure must retain all peer mappings.
  *out={};
  // Read existing peer aliases BEFORE CUDA snapshots; never write or flush them.
  char gpu_bus[32]{};
  require(cuDeviceGetPCIBusId(gpu_bus,sizeof(gpu_bus),b->device)==CUDA_SUCCESS,"snapshot GPU identity unavailable");
  const std::string bar="/sys/bus/pci/devices/"+engram_normalize_pci_bdf(gpu_bus)+"/resource1";
  uint64_t addresses[3]={b->sq_dma->ioaddrs[0],b->cq_dma->ioaddrs[0],b->payload_dma->ioaddrs[0]};
  uint32_t* targets[3]={out->bar_sq,out->bar_cq,out->bar_payload};
  for(unsigned i=0;i<3;++i)out->bar_status[i]=engram_read_bar_words(bar.c_str(),b->gpu_bar1_first,b->gpu_bar1_last,addresses[i],targets[i]);
  out->sq_last_index=(state.sq_tail+b->q.depth-1)%b->q.depth;out->cq_pending_index=state.cq_head;
  out->bar_slot_status[0]=engram_read_bar_words(bar.c_str(),b->gpu_bar1_first,b->gpu_bar1_last,addresses[0],out->bar_sq_last,16,out->sq_last_index*64);
  out->bar_slot_status[1]=engram_read_bar_words(bar.c_str(),b->gpu_bar1_first,b->gpu_bar1_last,addresses[1],out->bar_cq_pending,4,out->cq_pending_index*16);
  out->cpu_regs[0]=*reg(*b,0x14);out->cpu_regs[1]=*reg(*b,0x1c);
  ck(cudaMemcpy(out->cuda_sq,b->q.sq,64,cudaMemcpyDeviceToHost));
  ck(cudaMemcpy(out->cuda_cq,b->q.cq,64,cudaMemcpyDeviceToHost));
  ck(cudaMemcpy(out->cuda_payload,b->payload,64,cudaMemcpyDeviceToHost));
  ck(cudaMemcpy(out->sq_last,b->q.sq+out->sq_last_index,64,cudaMemcpyDeviceToHost));
  ck(cudaMemcpy(out->cq_pending,b->q.cq+out->cq_pending_index,16,cudaMemcpyDeviceToHost));
  ck(cudaMemcpy(&out->timeout_trace,b->q.failure_trace,sizeof(FailureTrace),cudaMemcpyDeviceToHost));
  auto* gpu_cc=reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(b->q.sq_db)-doorbell_offset(b->q.qid,b->ctrl->dstrd,false)+0x14);
  // Use existing result storage only after its failure receipt was downloaded.
  peer_mmio_snapshot<<<1,1>>>(gpu_cc,gpu_cc+2,reinterpret_cast<uint32_t*>(b->result));
  ck(cudaGetLastError());ck(cudaDeviceSynchronize());
  ck(cudaMemcpy(out->gpu_regs,b->result,8,cudaMemcpyDeviceToHost));b->hazard=false;return 0;
 } catch(const std::exception& e) {std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
namespace {
__global__ void admin_direction_gpu_db(uint32_t* doorbell) {
 if(blockIdx.x || threadIdx.x)return;
 asm volatile("st.relaxed.mmio.sys.global.u32 [%0], %1;" :: "l"(doorbell),"r"(1u) : "memory");
}
void admin_direction_ring_gpu(Broker& b,bool& cuda_uncertain) {
 auto* base=reinterpret_cast<char*>(b.q.sq_db)-doorbell_offset(b.q.qid,b.ctrl->dstrd,false);
 cuda_uncertain=true;
 admin_direction_gpu_db<<<1,1>>>(reinterpret_cast<uint32_t*>(base+0x1000));
 ck(cudaGetLastError());ck(cudaDeviceSynchronize());cuda_uncertain=false;
}
void admin_direction_ring_cpu(Broker& b) {
 std::atomic_thread_fence(std::memory_order_seq_cst);*reg(b,0x1000)=1;
}
bool admin_direction_poll(volatile uint32_t* cq) {
 const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);
 while(!(cq[3]&(1u<<16))) {
  if(std::chrono::steady_clock::now()>=end)return false;
  std::this_thread::sleep_for(std::chrono::microseconds(50));
 }
 std::atomic_thread_fence(std::memory_order_acquire);return true;
}
}
extern "C" int eg_nvme_admin_direction_case(void* handle,unsigned mode,EngramAdminDirection* out) {
 auto* b=static_cast<Broker*>(handle);bool cuda_uncertain=false,started=false;
 try {
  require(b && out && mode<4 && b->peer_read_diagnostic && b->owner_fd<0 &&
          !b->hazard && !b->busy,"admin matrix requires idle exclusive diagnostic; no native IO wave");
  *out={};out->mode=mode;out->cid=0x7201u+mode;
  out->host_reference_rc=out->status=out->sq_bar_rc=out->data_bar_rc=-1;
  ck(cudaSetDevice(b->device));b->hazard=true;started=true;
  // Rebuild the known Host AQ only for a reference. After RDY0 it is destroyed;
  // the dedicated depth-2 engine below is identical in A/B/C/D.
  if(!b->aq) {
   require(b->api.nvm_aq_create_(&b->aq,b->ctrl,b->aq_dma)==0,"matrix reference AQ failed");
   b->quiesced=false;correct_admin_geometry(*b);
  }
  nvm_ctrl_info info{};
  out->host_reference_rc=b->api.nvm_admin_ctrl_info_(b->aq,&info,
      static_cast<char*>(b->aq_mem)+8192,b->aq_dma->ioaddrs[2]);
  require(out->host_reference_rc==0,"matrix Host Identify reference failed");
  unsigned char reference[4096];std::memcpy(reference,static_cast<char*>(b->aq_mem)+8192,4096);
  std::memcpy(out->reference,reference,64);
  disable(*b);b->api.nvm_aq_destroy_(b->aq);b->aq=nullptr;
  b->sq_created=b->cq_created=false;
  std::memset(b->aq_mem,0,8192);std::memset(static_cast<char*>(b->aq_mem)+8192,0xa5,4096);
  out->asq=mode==2?b->sq_dma->ioaddrs[0]:b->aq_dma->ioaddrs[0];
  out->acq=b->aq_dma->ioaddrs[1];
  out->destination=mode==3?b->payload_dma->ioaddrs[0]:b->aq_dma->ioaddrs[2];
  require(out->asq && out->acq && out->destination &&
          !((out->asq|out->acq|out->destination)&4095),"matrix DMA alignment invalid");
  out->command[0]=(out->cid<<16)|6u; // Identify controller, independent CID.
  out->command[6]=uint32_t(out->destination);out->command[7]=uint32_t(out->destination>>32);
  out->command[10]=1;
  if(mode==2) {
   cuda_uncertain=true;
   ck(cudaMemset(b->sq_mem,0,4096));
   ck(cudaMemcpy(b->sq_mem,out->command,64,cudaMemcpyHostToDevice));ck(cudaDeviceSynchronize());
   ck(cudaMemcpy(out->sq_cuda,b->sq_mem,64,cudaMemcpyDeviceToHost));cuda_uncertain=false;
   char bus[32]{};require(cuDeviceGetPCIBusId(bus,sizeof(bus),b->device)==CUDA_SUCCESS,"matrix GPU identity failed");
   const auto bar="/sys/bus/pci/devices/"+engram_normalize_pci_bdf(bus)+"/resource1";
   out->sq_bar_rc=engram_read_bar_words(bar.c_str(),b->gpu_bar1_first,b->gpu_bar1_last,out->asq,out->sq_bar,16);
   for(unsigned i=0;i<64;++i) {
    out->sq_cuda_mismatches+=reinterpret_cast<unsigned char*>(out->sq_cuda)[i]!=reinterpret_cast<unsigned char*>(out->command)[i];
    out->sq_bar_mismatches+=reinterpret_cast<unsigned char*>(out->sq_bar)[i]!=reinterpret_cast<unsigned char*>(out->command)[i];
   }
   require(!out->sq_bar_rc && !out->sq_cuda_mismatches && !out->sq_bar_mismatches,"matrix HBM ASQ bytes not verified");
  } else std::memcpy(b->aq_mem,out->command,64);
  if(mode==3) {
   cuda_uncertain=true;ck(cudaMemset(b->payload,0xa5,4096));ck(cudaDeviceSynchronize());cuda_uncertain=false;
  }
  // Admin SQ/CQ depth 2, 4KiB MPS, interrupts masked, no IO queues present.
  *reg(*b,0x0c)=UINT32_MAX;*reg(*b,0x24)=0x00010001;
  *reg(*b,0x28)=uint32_t(out->asq);*reg(*b,0x2c)=uint32_t(out->asq>>32);
  *reg(*b,0x30)=uint32_t(out->acq);*reg(*b,0x34)=uint32_t(out->acq>>32);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  out->aqa=*reg(*b,0x24);
  require(out->aqa==0x00010001 && *reg(*b,0x28)==uint32_t(out->asq) &&
          *reg(*b,0x2c)==uint32_t(out->asq>>32) && *reg(*b,0x30)==uint32_t(out->acq) &&
          *reg(*b,0x34)==uint32_t(out->acq>>32),"matrix admin register readback failed");
  b->quiesced=false;*reg(*b,0x14)=0x00460001;
  std::atomic_thread_fence(std::memory_order_seq_cst);wait_rdy(*b,true);
  out->cc=*reg(*b,0x14);out->csts=*reg(*b,0x1c);
  require(!(out->csts&2),"matrix controller fatal status");
  if(mode==1)admin_direction_ring_gpu(*b,cuda_uncertain);
  else admin_direction_ring_cpu(*b);
  auto* cq=reinterpret_cast<volatile uint32_t*>(static_cast<char*>(b->aq_mem)+4096);
  out->completion_seen=admin_direction_poll(cq)?1:0;
  for(unsigned i=0;i<4;++i)out->completion[i]=cq[i];
  if(out->completion_seen) {
   out->status=int(out->completion[3]>>17);
   out->cid_matches=(out->completion[3]&65535u)==out->cid;
   out->sqid_matches=(out->completion[2]>>16)==0;
   out->sqhead_matches=(out->completion[2]&65535u)==1;
  }
  // Timeout is an observation, never permission to free mappings before RDY0.
  disable(*b);out->quiesced_before_observation=1;
  unsigned char actual[4096];
  if(mode==3) {
   cuda_uncertain=true;ck(cudaMemcpy(actual,b->payload,4096,cudaMemcpyDeviceToHost));cuda_uncertain=false;
   char bus[32]{};require(cuDeviceGetPCIBusId(bus,sizeof(bus),b->device)==CUDA_SUCCESS,"matrix GPU identity failed");
   const auto bar="/sys/bus/pci/devices/"+engram_normalize_pci_bdf(bus)+"/resource1";
   uint32_t raw[1024]{};
   out->data_bar_rc=engram_read_bar_words(bar.c_str(),b->gpu_bar1_first,b->gpu_bar1_last,out->destination,raw,1024);
   std::memcpy(out->bar_actual,raw,64);
   for(unsigned i=0;i<4096;++i)out->bar_mismatches+=reinterpret_cast<unsigned char*>(raw)[i]!=reference[i];
  } else std::memcpy(actual,static_cast<char*>(b->aq_mem)+8192,4096);
  std::memcpy(out->actual,actual,64);
  for(unsigned i=0;i<4096;++i)out->data_mismatches+=actual[i]!=reference[i];
  b->hazard=false;return 0;
 } catch(const std::exception& e) {
  if(started && !cuda_uncertain) {
   try {disable(*b);b->hazard=false;} catch(...) {} // Failed RDY0 remains retained.
  }
  std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;
 }
}
extern "C" int eg_nvme_admin_peer_write_control(void* handle,EngramAdminPeerControl* out) {
 auto* b=static_cast<Broker*>(handle);
 try {
  require(b && out && b->peer_read_diagnostic && b->owner_fd<0 && !b->hazard &&
          b->busy && b->released && cudaEventQuery(b->consumed)==cudaSuccess,
          "admin control requires exclusive retired failed diagnostic");
  ck(cudaSetDevice(b->device));State state{};
  ck(cudaMemcpy(&state,b->q.state,sizeof(state),cudaMemcpyDeviceToHost));
  require(state.poisoned,"admin control only after failed native IO");
  *out={};out->host_identify_rc=out->gpu_identify_rc=out->gpu_status=out->bar_status=-1;
  // Tear down the failed IO controller state before any independent control.
  // Existing HBM mappings remain pinned. No IO doorbell is re-rung by CPU.
  disable(*b);b->hazard=true;
  b->api.nvm_aq_destroy_(b->aq);b->aq=nullptr;
  require(b->api.nvm_aq_create_(&b->aq,b->ctrl,b->aq_dma)==0,"admin control reset failed; retain mappings");
  correct_admin_geometry(*b);
  nvm_ctrl_info info{};
  out->host_identify_rc=b->api.nvm_admin_ctrl_info_(b->aq,&info,
      static_cast<char*>(b->aq_mem)+8192,b->aq_dma->ioaddrs[2]);
  if(out->host_identify_rc) {
   disable(*b);b->hazard=false;
   return 0; // An unsuccessful control remains evidence, never acceptance.
  }
  unsigned char reference[4096];std::memcpy(reference,static_cast<char*>(b->aq_mem)+8192,4096);
  std::memcpy(out->host_words,reference,64);
  ck(cudaMemset(b->payload,0xa5,4096));ck(cudaDeviceSynchronize());
  nvm_cmd_t command{};nvm_cpl_t completion{};command.dword[0]=6;
  command.dword[6]=uint32_t(b->payload_dma->ioaddrs[0]);
  command.dword[7]=uint32_t(b->payload_dma->ioaddrs[0]>>32);command.dword[10]=1;
  // CPU AQ/ACQ is administration only. SSD data target is pinned HBM.
  out->gpu_identify_rc=b->api.nvm_raw_rpc_(b->aq,&command,&completion);
  out->gpu_status=int((completion.dword[3]>>17)&0x7ff);
  // Even a failed/timeout admin operation must stop DMA before observation/free.
  disable(*b);
  char gpu_bus[32]{};
  require(cuDeviceGetPCIBusId(gpu_bus,sizeof(gpu_bus),b->device)==CUDA_SUCCESS,"admin control GPU identity unavailable");
  const std::string bar="/sys/bus/pci/devices/"+engram_normalize_pci_bdf(gpu_bus)+"/resource1";
  uint32_t bar_data[1024]{},cuda_data[1024]{};
  out->bar_status=engram_read_bar_words(bar.c_str(),b->gpu_bar1_first,b->gpu_bar1_last,
      b->payload_dma->ioaddrs[0],bar_data,1024);
  ck(cudaMemcpy(cuda_data,b->payload,4096,cudaMemcpyDeviceToHost));
  std::memcpy(out->bar_words,bar_data,64);std::memcpy(out->cuda_words,cuda_data,64);
  for(unsigned i=0;i<4096;++i) {
   if(!out->bar_status)out->bar_mismatches+=reinterpret_cast<unsigned char*>(bar_data)[i]!=reference[i];
   out->cuda_mismatches+=reinterpret_cast<unsigned char*>(cuda_data)[i]!=reference[i];
  }
  b->hazard=false;return 0;
 } catch(const std::exception& e) {std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;}
}
