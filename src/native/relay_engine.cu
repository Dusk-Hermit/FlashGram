#include <cuda_runtime.h>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" {
void* eg_uring_open(const char*, uint64_t, unsigned, int*);
int eg_uring_close(void*);
int eg_uring_read_registered(void*, const uint64_t*, unsigned);
void* eg_uring_buffers(void*);
int eg_uring_pending(void*);
}
namespace {
thread_local char last_error[1024];
struct CudaError : std::runtime_error { using std::runtime_error::runtime_error; };
void ck(cudaError_t e) { if (e != cudaSuccess) throw CudaError(cudaGetErrorString(e)); }
void require(bool b, const char* why) { if (!b) throw std::runtime_error(why); }
bool complete(cudaEvent_t e) {
  auto rc = cudaEventQuery(e); if (rc == cudaErrorNotReady) return false;
  ck(rc); return true;
}
enum Phase { free_slot, requested, reading, enqueued, released, failed };
struct Mailbox { uint32_t count, error; uint64_t blocks[32], upload[32]; };
struct Slot {
  void* reader = nullptr; void* host = nullptr;
  Mailbox *mailbox = nullptr, *device_mailbox = nullptr;
  uint64_t* input = nullptr; unsigned char* output = nullptr; int* device_count = nullptr;
  cudaEvent_t request_done{}, ready{}, consumed{};
  cudaStream_t io{}, consumer{};
  Phase phase = free_slot; uint32_t generation = 0;
  bool registered = false, cancelled = false, borrowed = false;
  std::string error;
  ~Slot() {
    if (registered) cudaHostUnregister(host);
    if (reader) eg_uring_close(reader);
    if (mailbox) cudaFreeHost(mailbox);
    cudaFree(input); cudaFree(output); cudaFree(device_count);
    if (request_done) cudaEventDestroy(request_done);
    if (ready) cudaEventDestroy(ready);
    if (consumed) cudaEventDestroy(consumed);
    if (io) cudaStreamDestroy(io);
  }
};
__global__ void publish(Mailbox* m, int* output_count, const uint64_t* blocks,
 const int* count_ptr, int count, uint32_t capacity, uint64_t block_count) {
  if (threadIdx.x || blockIdx.x) return;
  count = count_ptr ? *count_ptr : count;
  m->error = count < 0 || count > int(capacity);
  m->count = m->error ? 0 : count;
  *output_count = m->count;
  for (int i = 0; i < int(m->count); ++i) {
    uint64_t b = blocks[i]; m->blocks[i] = b;
    if (b >= block_count) m->error = 1;
    for (int j = 0; j < i; ++j) if (blocks[j] == b) m->error = 1;
  }
  __threadfence_system(); // Host reads only after request_done event is complete.
}
struct Context {
  int device; unsigned capacity; uint64_t block_count;
  std::mutex mutex; std::condition_variable changed;
  std::vector<std::unique_ptr<Slot>> slots;
  std::thread worker; bool stopping = false, fatal = false;
  cudaStream_t observer{};
  Context(const char* path, uint64_t blocks, unsigned cap, unsigned count, int gpu)
    : device(gpu), capacity(cap), block_count(blocks) {
    require(cap && cap <= 32 && count && count <= 8, "relay capacity/slots out of bounds");
    ck(cudaSetDevice(device));
    for (unsigned i = 0; i < count; ++i) {
      auto s = std::make_unique<Slot>(); int error = 0;
      s->reader = eg_uring_open(path, blocks, cap, &error);
      if (!s->reader) throw std::runtime_error(std::string("io_uring open: ") + std::strerror(error));
      s->host = eg_uring_buffers(s->reader);
      ck(cudaHostRegister(s->host, cap * 4096, cudaHostRegisterDefault)); s->registered = true;
      ck(cudaHostAlloc(&s->mailbox, sizeof(Mailbox), cudaHostAllocMapped));
      ck(cudaHostGetDevicePointer(&s->device_mailbox, s->mailbox, 0));
      ck(cudaMalloc(&s->input, cap * sizeof(uint64_t)));
      ck(cudaMalloc(&s->output, cap * 1024)); ck(cudaMalloc(&s->device_count, sizeof(int)));
      ck(cudaStreamCreateWithFlags(&s->io, cudaStreamNonBlocking));
      ck(cudaEventCreateWithFlags(&s->request_done, cudaEventDisableTiming));
      ck(cudaEventCreateWithFlags(&s->ready, cudaEventDisableTiming));
      ck(cudaEventCreateWithFlags(&s->consumed, cudaEventDisableTiming));
      slots.push_back(std::move(s));
    }
    ck(cudaStreamCreateWithFlags(&observer, cudaStreamNonBlocking));
    worker = std::thread([this] { work(); });
  }
  ~Context() { if (observer) cudaStreamDestroy(observer); }
  Slot& lookup(uint64_t ticket) {
    uint32_t id = uint32_t(ticket), generation = ticket >> 32;
    require(id < slots.size() && generation && slots[id]->generation == generation, "stale relay ticket");
    return *slots[id];
  }
  void work() {
    try { ck(cudaSetDevice(device)); }
    catch (...) { std::lock_guard<std::mutex> lock(mutex); fatal = true; changed.notify_all(); return; }
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex);
      if (stopping) return;
      if (fatal) { changed.wait_for(lock, std::chrono::milliseconds(1)); continue; }
      bool progressed = false;
      for (auto& ptr : slots) {
        Slot& s = *ptr;
        try {
          if (s.phase == released && complete(s.consumed)) {
            s.phase = free_slot; progressed = true; changed.notify_all();
          }
          if (s.phase == enqueued && s.cancelled && complete(s.ready)) {
            s.phase = free_slot; progressed = true; changed.notify_all();
          }
          if (s.phase != requested) continue;
          cudaError_t event = cudaEventQuery(s.request_done);
          if (event == cudaErrorNotReady) continue;
          ck(event);
          if (s.cancelled) { s.phase = free_slot; changed.notify_all(); continue; }
          if (s.mailbox->error) throw std::runtime_error("GPU request rejected invalid count/block/duplicates");
          s.phase = reading;
          unsigned n = s.mailbox->count;
          // The worker owns this reader/pool until H2D AND the consumer retire.
          lock.unlock();
          int rc = eg_uring_read_registered(s.reader, s.mailbox->blocks, n);
          lock.lock();
          if (rc) {
            if (eg_uring_pending(s.reader) > 0) fatal = true;
            throw std::runtime_error(std::string("io_uring read: ") + std::strerror(-rc));
          }
          if (s.cancelled) { s.phase = free_slot; changed.notify_all(); continue; }
          if (n) ck(cudaMemcpy2DAsync(s.output, 1024, s.host, 4096, 1024, n, cudaMemcpyHostToDevice, s.io));
          ck(cudaEventRecord(s.ready, s.io)); // MUST be issued before wait_ready may wait on this event.
          s.phase = enqueued; progressed = true; changed.notify_all();
        } catch (const std::exception& e) {
          // CUDA errors may leave a copy in flight: don't release its registered pool.
          if (dynamic_cast<const CudaError*>(&e)) fatal = true;
          s.error = e.what(); s.phase = failed; changed.notify_all();
          if (fatal) break;
        }
      }
      if (!progressed) changed.wait_for(lock, std::chrono::milliseconds(1));
    }
  }
};
template<class F> int guarded(F f) {
  try { f(); return 0; } catch (const std::exception& e) {
    std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return -1;
  }
}
uint64_t submit(Context& c, const uint64_t* blocks, const int* device_count, int n,
 cudaStream_t stream, bool from_host) {
  std::lock_guard<std::mutex> lock(c.mutex);
  require(!c.fatal && !c.stopping, "relay is fail-stop/stopping");
  require(n >= 0 && n <= int(c.capacity), "relay count exceeds credits");
  require(blocks || (!n && !device_count), "null device input");
  ck(cudaSetDevice(c.device));
  for (uint32_t id = 0; id < c.slots.size(); ++id) {
    Slot& s = *c.slots[id];
    if (s.phase != free_slot) continue;
    require(s.generation != UINT32_MAX, "ticket generation exhausted; recreate context");
    s.phase = requested; s.cancelled = s.borrowed = false; s.error.clear(); ++s.generation;
    try {
    if (from_host) {
      if (n) std::memcpy(s.mailbox->upload, blocks, n * sizeof(uint64_t));
      if (n) ck(cudaMemcpyAsync(s.input, s.mailbox->upload, n * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
      blocks = s.input;
    }
    publish<<<1, 1, 0, stream>>>(s.device_mailbox, s.device_count, blocks, device_count, n, c.capacity, c.block_count);
    cudaError_t launch = cudaGetLastError();
    if (launch != cudaSuccess) { c.fatal = true; ck(launch); }
    cudaError_t record = cudaEventRecord(s.request_done, stream);
    if (record != cudaSuccess) { c.fatal = true; ck(record); }
    } catch (...) { c.fatal = true; c.changed.notify_all(); throw; }
    c.changed.notify_all();
    return (uint64_t(s.generation) << 32) | id;
  }
  throw std::runtime_error("relay backpressure: all buffer leases occupied");
}
void wait_ready(Context& c, uint64_t ticket, cudaStream_t consumer, unsigned timeout_ms) {
  std::unique_lock<std::mutex> lock(c.mutex);
  Slot& s = c.lookup(ticket);
  bool done = c.changed.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
    return c.fatal || (s.phase != requested && s.phase != reading);
  });
  require(done, "relay wait deadline exceeded; ticket remains leased");
  require(!c.fatal, "relay fail-stop: worker/DMA ownership uncertain");
  if (s.phase == failed) throw std::runtime_error(s.error);
  require(s.phase == enqueued && !s.cancelled && !s.borrowed, "relay ticket cancelled/retired/already borrowed");
  ck(cudaSetDevice(c.device)); ck(cudaStreamWaitEvent(consumer, s.ready, 0));
  s.borrowed = true; s.consumer = consumer;
}
}
extern "C" const char* eg_relay_error() { return last_error; }
extern "C" void* eg_relay_open(const char* path, uint64_t blocks, unsigned cap, unsigned slots, int gpu) {
  try { return new Context(path, blocks, cap, slots, gpu); }
  catch (const std::exception& e) { std::snprintf(last_error, sizeof(last_error), "%s", e.what()); return nullptr; }
}
extern "C" int eg_relay_submit_host(void* ctx, const uint64_t* blocks, int n, void* stream, uint64_t* ticket) {
  return guarded([&] { *ticket = submit(*static_cast<Context*>(ctx), blocks, nullptr, n, reinterpret_cast<cudaStream_t>(stream), true); });
}
extern "C" int eg_relay_submit_device(void* ctx, const uint64_t* blocks, const int* count, int upper_bound, void* stream, uint64_t* ticket) {
  return guarded([&] { *ticket = submit(*static_cast<Context*>(ctx), blocks, count, upper_bound, reinterpret_cast<cudaStream_t>(stream), false); });
}
extern "C" int eg_relay_wait(void* ctx, uint64_t ticket, void* stream, unsigned timeout_ms) {
  return guarded([&] { wait_ready(*static_cast<Context*>(ctx), ticket, reinterpret_cast<cudaStream_t>(stream), timeout_ms); });
}
extern "C" int eg_relay_view(void* ctx, uint64_t ticket, void** output, void** count) {
  return guarded([&] { auto& c = *static_cast<Context*>(ctx); std::lock_guard<std::mutex> lock(c.mutex);
    auto& s = c.lookup(ticket); require(s.phase != free_slot, "retired relay ticket"); *output = s.output; *count = s.device_count; });
}
extern "C" int eg_relay_release(void* ctx, uint64_t ticket, void* stream) {
  return guarded([&] { auto& c = *static_cast<Context*>(ctx); std::lock_guard<std::mutex> lock(c.mutex);
    auto& s = c.lookup(ticket); auto consumer = reinterpret_cast<cudaStream_t>(stream);
    require(s.phase == enqueued && s.borrowed && s.consumer == consumer && !c.fatal, "release must follow the sole consumer stream");
    ck(cudaSetDevice(c.device)); ck(cudaEventRecord(s.consumed, consumer)); s.phase = released; c.changed.notify_all(); });
}
extern "C" int eg_relay_cancel(void* ctx, uint64_t ticket) {
  return guarded([&] { auto& c = *static_cast<Context*>(ctx); std::lock_guard<std::mutex> lock(c.mutex);
    auto& s = c.lookup(ticket); require(!s.borrowed && !c.fatal && s.phase != released, "cannot cancel borrowed/fail-stop relay ticket");
    s.cancelled = true;
    if (s.phase == failed && eg_uring_pending(s.reader) == 0) s.phase = free_slot;
    c.changed.notify_all(); });
}
extern "C" int eg_relay_query(void* ctx, uint64_t ticket, int* phase) {
  return guarded([&] { auto& c = *static_cast<Context*>(ctx); std::lock_guard<std::mutex> lock(c.mutex); *phase = c.lookup(ticket).phase; });
}
// Host observation is test-only. The IO path itself has no host payload snapshots.
extern "C" int eg_relay_observe(void* ctx, uint64_t ticket, void* output, unsigned bytes, unsigned timeout_ms, unsigned* count) {
  return guarded([&] { auto& c = *static_cast<Context*>(ctx); wait_ready(c, ticket, c.observer, timeout_ms);
    Slot* s; { std::lock_guard<std::mutex> lock(c.mutex); s = &c.lookup(ticket); *count = s->mailbox->count; }
    require(bytes >= *count * 1024, "observation buffer too small");
    if (*count) ck(cudaMemcpyAsync(output, s->output, *count * 1024, cudaMemcpyDeviceToHost, c.observer));
    ck(cudaEventRecord(s->consumed, c.observer));
    { std::lock_guard<std::mutex> lock(c.mutex); s->phase = released; c.changed.notify_all(); }
    ck(cudaStreamSynchronize(c.observer));
  });
}
extern "C" int eg_relay_close(void* ctx) {
  return guarded([&] { auto* c = static_cast<Context*>(ctx); require(c, "null relay");
    { std::lock_guard<std::mutex> lock(c->mutex); require(!c->fatal, "fail-stop relay retains registered buffers");
      for (auto& s : c->slots) require(s->phase == free_slot, "relay has outstanding buffer leases");
      c->stopping = true; c->changed.notify_all(); }
    c->worker.join(); ck(cudaSetDevice(c->device)); delete c;
  });
}
