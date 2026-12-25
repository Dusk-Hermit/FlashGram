#include "nvme_engine.cuh"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
thread_local char error[512];
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
using namespace engram::nvme;
template<class R=Read> struct TestQueue {
  Command *sq = nullptr; Completion *cq = nullptr; uint32_t* db = nullptr;
  State* state = nullptr; R* reads = nullptr; Result* result = nullptr;
  int *device_count=nullptr, *upstream_error=nullptr;
  cudaStream_t stream{};
  TestQueue() {
    check(cudaHostAlloc(&sq, 4096, cudaHostAllocMapped));
    check(cudaHostAlloc(&cq, 4096, cudaHostAllocMapped));
    check(cudaHostAlloc(&db, 4096, cudaHostAllocMapped));
    check(cudaMallocManaged(&state, sizeof(State))); *state = State{};
    check(cudaMallocManaged(&reads, sizeof(R) * 64));
    check(cudaMallocManaged(&result, sizeof(Result)));
    check(cudaMallocManaged(&device_count,sizeof(int))); *device_count=0;
    check(cudaMallocManaged(&upstream_error,sizeof(int))); *upstream_error=0;
    std::memset(sq, 0, 4096); std::memset(cq, 0, 4096); std::memset(db, 0, 4096);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~TestQueue() {
    cudaStreamDestroy(stream); cudaFree(result); cudaFree(reads); cudaFree(state);
    cudaFree(device_count); cudaFree(upstream_error);
    cudaFreeHost(db); cudaFreeHost(cq); cudaFreeHost(sq);
  }
};
}
extern "C" const char* eg_nvme_test_error() { return error; }
extern "C" int eg_nvme_retry_test(int device,int retries,int failures,unsigned status_flags,uint64_t* stats) {
  try {
    if(retries<0 || retries>3 || failures<0 || failures>4 || !stats)
      throw std::runtime_error("invalid retry fixture");
    check(cudaSetDevice(device)); TestQueue<VariableRead> t;
    Command* sq; Completion* cq; uint32_t* db;
    check(cudaHostGetDevicePointer(&sq,t.sq,0)); check(cudaHostGetDevicePointer(&cq,t.cq,0));
    check(cudaHostGetDevicePointer(&db,t.db,0));
    Queue q{sq,cq,db,db+1,t.state,{64,4096,1,512,4096},8,1};
    *t.device_count=2;
    for(int i=0;i<2;++i) t.reads[i]={64+uint64_t(i)*2,0x100000ull+uint64_t(i)*4096,0,2};
    std::atomic<bool> stop{false}; unsigned rounds=0;
    std::thread controller([&] {
      unsigned head=0,tail=0,phase=1;
      auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
      while(!stop.load() && std::chrono::steady_clock::now()<deadline) {
        unsigned submitted=__atomic_load_n(t.db,__ATOMIC_ACQUIRE);
        if(submitted==head) { std::this_thread::yield(); continue; }
        unsigned cids[2],n=0;
        while(head!=submitted && n<2) { cids[n++]=t.sq[head].dw[0]>>16; head=(head+1)%8; }
        if(n!=2) return;
        if(status_flags==0x10000) { ++rounds; continue; } // Unknown completion: never retry.
        for(unsigned i=0;i<n;++i) {
          auto& entry=t.cq[tail]; entry.dw[0]=entry.dw[1]=0; entry.dw[2]=head|(1u<<16);
          unsigned status=rounds<unsigned(failures) && i==0 ? 2|status_flags : 0;
          __atomic_store_n(entry.dw+3,cids[i]|(phase<<16)|(status<<17),__ATOMIC_RELEASE);
          if(++tail==8) { tail=0; phase^=1; }
        }
        ++rounds;
      }
    });
    variable_wave<false><<<1,1,0,t.stream>>>(q,t.reads,t.device_count,t.upstream_error,
        2,0,2,status_flags==0x10000?1000000ull:2000000000ull,t.result,unsigned(retries));
    auto rc=cudaStreamSynchronize(t.stream); stop.store(true); controller.join(); check(rc);
    stats[0]=t.state->submitted; stats[1]=t.state->completed; stats[2]=t.result->error;
    stats[3]=t.result->completions; stats[4]=t.result->reserved&65535; stats[5]=t.state->poisoned;
    stats[6]=t.result->first_status; stats[7]=rounds;
    return 0;
  } catch(const std::exception& e) { std::snprintf(error,sizeof(error),"%s",e.what()); return -1; }
}
// mode: 0 reverse CQ order; 1 READ error; 2 duplicate CID; 3 wrong SQID;
// 4 no completion/timeout; 5 invalid descriptor before any doorbell.
extern "C" int eg_nvme_test(int device, uint32_t depth, uint32_t batches, int mode, uint64_t* stats) {
  try {
    if (depth < 2 || depth > 64 || batches > 1000 || mode < 0 || mode > 10) throw std::runtime_error("invalid test parameters");
    check(cudaSetDevice(device));
    TestQueue<> t;
    Command* dsq; Completion* dcq; uint32_t* ddb;
    check(cudaHostGetDevicePointer(&dsq, t.sq, 0)); check(cudaHostGetDevicePointer(&dcq, t.cq, 0));
    check(cudaHostGetDevicePointer(&ddb, t.db, 0));
    Queue q{dsq, dcq, ddb, ddb + 1, t.state, {64, 4096, 1, 512, 4096}, depth, 1};
    uint32_t hw_head = 0, hw_cq = 0, hw_phase = 1, expected = 0;
    for (uint32_t batch = 0; batch < batches; ++batch) {
      uint32_t n = std::min<uint32_t>(depth - 1, 8);
      for (uint32_t i = 0; i < n; ++i) t.reads[i] = {64 + i * 2, 0x100000ull + i * 4096};
      if (mode == 5) t.reads[0].prp1 = 3;
      if (mode == 6) t.reads[0].slba = 64 + 4096 - 1;
      if (mode == 7 && n > 1) t.reads[1].prp1 = t.reads[0].prp1 + 512;
      if (mode == 8) t.reads[0].prp1 = 4092;
      std::atomic<bool> stop{false};
      std::thread controller([&] {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (__atomic_load_n(t.db, __ATOMIC_ACQUIRE) == hw_head && !stop.load()) {
          if (std::chrono::steady_clock::now() > deadline) return;
          std::this_thread::yield();
        }
        if (stop.load() || (mode >= 4 && mode <= 8)) return;
        uint32_t tail = __atomic_load_n(t.db, __ATOMIC_ACQUIRE);
        std::vector<Command> commands;
        while (hw_head != tail) { commands.push_back(t.sq[hw_head]); hw_head = (hw_head + 1) % depth; }
        for (auto it = commands.rbegin(); it != commands.rend(); ++it) {
          // Validate the actual GPU-built command, including reserved dwords.
          uint32_t cid = it->dw[0] >> 16;
          if (cid >= n) { stop.store(true); return; }
          Command oracle = encode({64 + cid * 2, 0x100000ull + cid * 4096}, uint16_t(cid), q.limits);
          if (std::memcmp(&oracle, &*it, 64)) { stop.store(true); return; }
          Completion& c = t.cq[hw_cq];
          c.dw[0] = c.dw[1] = 0;
          c.dw[2] = hw_head | ((mode == 3 ? 2u : 1u) << 16);
          uint32_t actual_cid = mode == 2 ? 0 : cid;
          uint32_t status = mode == 1 && cid == 0 ? 2 : 0;
          if (mode == 10) status = 0x6000; // M/DNR alone must not be mistaken for SC/SCT.
          __atomic_store_n(c.dw + 3, actual_cid | (hw_phase << 16) | (status << 17), __ATOMIC_RELEASE);
          if (++hw_cq == depth) { hw_cq = 0; hw_phase ^= 1; }
          if (mode == 9) return; // Partial completion then timeout must retain ownership.
        }
      });
      kernel<false><<<1, 1, 0, t.stream>>>(q, t.reads, n, mode == 4 ? 1000000ull : 2000000000ull, t.result);
      cudaError_t sync = cudaStreamSynchronize(t.stream); // Test observation, not production API.
      stop.store(true); controller.join(); check(sync);
      expected = (mode == 0 || mode == 10) ? ok : mode == 1 ? io_error : (mode == 4 || mode == 9) ? timeout : (mode >= 5 && mode <= 8) ? invalid : protocol;
      if (t.result->error != expected) throw std::runtime_error("unexpected queue result");
      if (mode == 2 || mode == 3 || mode == 4 || mode == 9) {
        kernel<false><<<1, 1, 0, t.stream>>>(q, t.reads, n, 1000000, t.result);
        check(cudaStreamSynchronize(t.stream));
        if (t.result->error != poisoned) throw std::runtime_error("failed queue was reused");
        break;
      }
      if (mode >= 5 && mode <= 8) break;
    }
    stats[0] = t.state->submitted; stats[1] = t.state->completed;
    stats[2] = t.state->cq_head; stats[3] = t.state->phase;
    stats[4] = t.state->poisoned; stats[5] = expected;
    return 0;
  } catch (const std::exception& e) { std::snprintf(error, sizeof(error), "%s", e.what()); return -1; }
}
extern "C" int eg_nvme_wire(uint32_t nsid, uint64_t slba, uint64_t prp1, uint16_t cid,
 uint64_t first, uint64_t count, void* output) {
  engram::nvme::Read read{slba, prp1}; engram::nvme::Limits limits{first, count, nsid, 512, 4096};
  if (!engram::nvme::valid(read, limits)) return -1;
  auto command = engram::nvme::encode(read, cid, limits); std::memcpy(output, &command, 64); return 0;
}

// Real MMIO instantiation, compiled for SM80/SM89. Mapping/visibility are owned by
// the optional libnvm broker; this is not exported as an arbitrary-pointer Python API.
extern "C" cudaError_t eg_nvme_launch(engram::nvme::Queue q, const engram::nvme::Read* reads,
 uint32_t count, uint64_t cycles, engram::nvme::Result* result, cudaStream_t stream) {
  engram::nvme::kernel<true><<<1, 1, 0, stream>>>(q, reads, count, cycles, result);
  return cudaGetLastError();
}

// Variable-length protocol/RAM-CQ validation only: no physical device or DMA.
extern "C" int eg_nvme_variable_test(int device, uint32_t batches, int fault, uint64_t* stats) {
  try {
    if (!stats || batches<1 || batches>1000 || fault<0 || fault>5)
      throw std::runtime_error("invalid variable queue test parameters");
    check(cudaSetDevice(device));
    TestQueue<VariableRead> t;
    Command* sq; Completion* cq; uint32_t* db;
    check(cudaHostGetDevicePointer(&sq,t.sq,0));
    check(cudaHostGetDevicePointer(&cq,t.cq,0));
    check(cudaHostGetDevicePointer(&db,t.db,0));
    Queue q{sq,cq,db,db+1,t.state,{64,4096,1,512,4096},16,1};
    uint32_t head=0, cq_head=0, phase=1;
    for (uint32_t batch=0;batch<batches;++batch) {
      for (uint32_t i=0;i<8;++i) {
        uint32_t count=uint32_t((batch*8+i)%16)+1;
        uint64_t prp=0x100000ull+i*16384;
        t.reads[i]={64+i*16,prp,count>8 ? prp+8192 : 0,count};
      }
      if (fault==1) { t.reads[0].sector_count=9; t.reads[0].prp2=t.reads[1].prp1; }
      if (fault==2) { t.reads[0].sector_count=9; t.reads[0].prp2=0; }
      if (fault==3) t.reads[0].slba=64+4096;
      *t.device_count=fault==4 ? 9 : 8;
      *t.upstream_error=fault==5 ? 1 : 0;
      std::atomic<bool> stop{false}, mismatch{false};
      std::thread controller([&] {
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while (__atomic_load_n(t.db,__ATOMIC_ACQUIRE)==head && !stop.load()) {
          if (std::chrono::steady_clock::now()>deadline) { mismatch=true; return; }
          std::this_thread::yield();
        }
        if (stop.load()) return;
        uint32_t tail=__atomic_load_n(t.db,__ATOMIC_ACQUIRE);
        std::vector<Command> commands;
        while (head!=tail) { commands.push_back(t.sq[head]); head=(head+1)%16; }
        for (auto it=commands.rbegin();it!=commands.rend();++it) {
          uint32_t cid=it->dw[0]>>16;
          if (cid>=8) { mismatch=true; return; }
          Command expected=encode_variable(t.reads[cid],uint16_t(cid),q.limits);
          if (std::memcmp(&expected,&*it,64)) { mismatch=true; return; }
          Completion& c=t.cq[cq_head]; c.dw[0]=c.dw[1]=0; c.dw[2]=head|(1u<<16);
          __atomic_store_n(c.dw+3,cid|(phase<<16),__ATOMIC_RELEASE);
          if (++cq_head==16) { cq_head=0; phase^=1; }
        }
      });
      variable_wave<false><<<1,1,0,t.stream>>>(q,t.reads,t.device_count,
          t.upstream_error,8,0,8,2000000000ull,t.result);
      cudaError_t sync=cudaStreamSynchronize(t.stream);
      stop=true; controller.join(); check(sync);
      if (mismatch || t.result->error!=(fault ? invalid : ok))
        throw std::runtime_error("variable queue validation failed");
      if (fault) break;
    }
    stats[0]=t.state->submitted; stats[1]=t.state->completed;
    stats[2]=t.state->cq_head; stats[3]=t.state->phase;
    stats[4]=t.state->poisoned; stats[5]=t.result->error;
    return 0;
  } catch (const std::exception& e) { std::snprintf(error,sizeof(error),"%s",e.what()); return -1; }
}

extern "C" int eg_nvme_variable_wire(uint32_t nsid, uint64_t slba, uint64_t prp1,
 uint64_t prp2, uint32_t sectors, uint16_t cid, uint64_t first, uint64_t count, void* output) {
  VariableRead read{slba,prp1,prp2,sectors}; Limits limits{first,count,nsid,512,4096};
  if (!output || !valid_variable(read,limits)) return -1;
  auto command=encode_variable(read,cid,limits); std::memcpy(output,&command,64); return 0;
}

// Compile the real variable-length MMIO queue for SM80/SM89 as well. Physical
// provider registration/credits are NOT supplied by this protocol-level entry.
extern "C" cudaError_t eg_nvme_variable_launch(engram::nvme::Queue q,
 const engram::nvme::VariableRead* reads, uint32_t count, uint64_t cycles,
 engram::nvme::Result* result, cudaStream_t stream) {
  engram::nvme::kernel<true><<<1,1,0,stream>>>(q,reads,count,cycles,result);
  return cudaGetLastError();
}

extern "C" cudaError_t eg_nvme_variable_wave_launch(engram::nvme::Queue q,
 const engram::nvme::VariableRead* reads, const int* count, const int* upstream_error,
 uint32_t capacity, uint32_t begin, uint32_t wave_size, uint64_t cycles,
 engram::nvme::Result* result, cudaStream_t stream, uint32_t retries) {
  engram::nvme::variable_wave<true><<<1,1,0,stream>>>(q,reads,count,upstream_error,
      capacity,begin,wave_size,cycles,result,retries);
  return cudaGetLastError();
}
