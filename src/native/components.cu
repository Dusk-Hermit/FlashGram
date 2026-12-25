// Original implementation; cache organization inspired by HKV/HugeCTR, no source
// copied. See docs/SOFTWARE_DESIGN.md for provenance and concurrency limitations.
#include "components.h"
#include "dependency.cuh"
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace {
using engram::check;
using U64 = unsigned long long;
thread_local std::string last_error;
constexpr int kRecord = 264, kWays = 32;

template<class T> struct Buffer {
  T* p = nullptr;
  size_t count;
  explicit Buffer(size_t n) : count(n) { if (n) check(cudaMalloc(&p, n * sizeof(T))); }
  ~Buffer() { if (p) cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Stream {
  cudaStream_t s{};
  bool owned = true;
  Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() { if (owned) cudaStreamDestroy(s); }
  void adopt(cudaStream_t external) {
    check(cudaStreamQuery(external));
    if (owned) check(cudaStreamDestroy(s));
    s = external; owned = false;
  }
};

__global__ void init_indices(const int64_t* rows, int* positions, int n,
                             int64_t start, int64_t count, int* error) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    positions[i] = i;
    if (rows[i] < start || rows[i] - start >= count) atomicExch(error, 1);
  }
}
__global__ void mark_unique(const int64_t* rows, int* flags, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = (i == 0 || rows[i] != rows[i - 1]);
}
__global__ void emit_plan(const int64_t* sorted, const int* positions,
                          const int* flags, const int* scan, int n,
                          int64_t start, const int64_t* hot, int nhot,
                          EgPlanView out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int u = scan[i] - 1;
  out.inverse[positions[i]] = u;
  if (i == n - 1) *out.count = scan[i];
  if (!flags[i]) return;
  int64_t row = sorted[i];
  out.unique_rows[u] = row;
  out.first_positions[u] = positions[i];  // CUB SortPairs is stable.
  int lo = 0, hi = nhot;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (hot[mid] < row) lo = mid + 1; else hi = mid;
  }
  out.hot_slots[u] = lo < nhot && hot[lo] == row ? lo : -1;
  // Invalid input is never allowed to escape as a usable IO address.
  if (*out.error) { out.blocks[u] = -1; out.offsets[u] = -1; }
  else {
    out.blocks[u] = (row - start) / 3;
    out.offsets[u] = int((row - start) % 3) * kRecord;
  }
}

__device__ float decode(unsigned char b) {
  int exponent = (b >> 3) & 15, mantissa = b & 7;
  if (exponent == 15 && mantissa == 7) return __int_as_float(0x7fc00000);
  // E4M3 normals map directly to IEEE exponent/mantissa fields. No FP8 ISA,
  // exponentiation or large LUT is needed on SM80; subnormals use exact 2^-9.
  unsigned bits = exponent ? (unsigned(exponent+120) << 23) | (unsigned(mantissa) << 20)
                           : __float_as_uint(float(mantissa) * 0x1p-9f);
  return __uint_as_float(bits | (unsigned(b & 128) << 24));
}
__global__ void dequant_scatter(const unsigned char* records, const int* inverse,
                                const int* offsets, int stride, int n, uint16_t* output) {
  int row = blockIdx.x, col = threadIdx.x;
  if (row >= n) return;
  const unsigned char* record = records + size_t(inverse[row]) * stride + (offsets ? offsets[row] : 0);
  float scale = __uint_as_float(unsigned(record[256 + col / 32]) << 23);
  output[size_t(row) * 256 + col] = __bfloat16_as_ushort(__float2bfloat16_rn(decode(record[col]) * scale));
}

__device__ unsigned bucket(int64_t row, int sets) {
  U64 x = U64(row);
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
  return unsigned(x % sets);
}
__global__ void cache_query(const int64_t* rows, int n, int sets,
                            const int64_t* tags, const unsigned char* data,
                            int* hits, unsigned char* output) {
  int i = blockIdx.x, lane = threadIdx.x;
  if (i >= n) return;
  size_t base = size_t(bucket(rows[i], sets)) * kWays;
  unsigned matches = __ballot_sync(0xffffffff, tags[base + lane] == rows[i]);
  int way = __ffs(matches) - 1;
  if (lane == 0) hits[i] = way >= 0;
  for (int b = lane; b < kRecord; b += kWays)
    output[size_t(i) * kRecord + b] = way < 0 ? 0 : data[(base + way) * kRecord + b];
}
__global__ void commit_keys(const int64_t* rows, U64* keys, int* indices, int n, int sets) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { keys[i] = (U64(bucket(rows[i], sets)) << 32) | unsigned(i); indices[i] = i; }
}
__global__ void commit_ranges(const U64* keys, int n, int* begin, int* end) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned set = unsigned(keys[i] >> 32);
  if (i == 0 || (keys[i - 1] >> 32) != set) begin[set] = i;
  if (i == n - 1 || (keys[i + 1] >> 32) != set) end[set] = i + 1;
}
__global__ void cache_commit(const int64_t* rows, const unsigned char* input,
                             const int* order, const int* begin, const int* end,
                             int64_t* tags, U64* scores, unsigned char* data,
                             U64 clock) {
  int set = blockIdx.x, lane = threadIdx.x;
  size_t base = size_t(set) * kWays;
  // One warp owns a set for the entire commit: no cross-warp lock or races.
  // Sort groups touches by set AND original first-use position.
  for (int j = begin[set]; j < end[set]; ++j) {
    int i = order[j];
    int64_t row = rows[i], tag = tags[base + lane];
    unsigned match = __ballot_sync(0xffffffff, tag == row);
    unsigned empty = __ballot_sync(0xffffffff, tag == -1);
    int way;
    if (match) way = __ffs(match) - 1;
    else if (empty) way = __ffs(empty) - 1;
    else {
      U64 score = scores[base + lane], minimum = score;
      for (int delta = 16; delta; delta >>= 1)
        minimum = min(minimum, __shfl_xor_sync(0xffffffff, minimum, delta));
      way = __ffs(__ballot_sync(0xffffffff, score == minimum)) - 1;
    }
    for (int b = lane; b < kRecord; b += kWays)
      data[(base + way) * kRecord + b] = input[size_t(i) * kRecord + b];
    if (lane == 0) { tags[base + way] = row; scores[base + way] = clock + i + 1; }
    __syncwarp();
  }
}

struct Context {
  int device, capacity, nhot, sets;
  int64_t start, rows;
  U64 clock = 0;
  Stream io, compute;
  engram::CudaEventDependency ready;
  Buffer<int64_t> input, sorted, unique, blocks, hot, tags;
  Buffer<int> positions, sorted_positions, flags, scan, inverse, first, hot_slots,
              offsets, count, error, hits, begins, ends;
  Buffer<U64> keys, sorted_keys, scores;
  Buffer<unsigned char> records, cache_data, query_output, disk_blocks;
  Buffer<uint16_t> bf16;
  std::unique_ptr<Buffer<unsigned char>> temp;
  size_t temp_bytes = 0;
  Context(int device_, int cap, int64_t start_, int64_t rows_, const int64_t* hot_, int nhot_, int sets_, bool cache_storage = true)
      : device(device_), capacity(cap), nhot(nhot_), sets(sets_), start(start_), rows(rows_),
        input(cap), sorted(cap), unique(cap), blocks(cap), hot(nhot_), tags(cache_storage ? size_t(sets_) * kWays : 0),
        positions(cap), sorted_positions(cap), flags(cap), scan(cap), inverse(cap), first(cap),
        hot_slots(cap), offsets(cap), count(1), error(1), hits(cap), begins(sets_), ends(sets_),
        keys(cap), sorted_keys(cap), scores(cache_storage ? size_t(sets_) * kWays : 0), records(size_t(cap) * kRecord),
        cache_data(cache_storage ? size_t(sets_) * kWays * kRecord : 0), query_output(size_t(cap) * kRecord),
        disk_blocks(size_t(cap) * 1024), bf16(size_t(cap) * 256) {
    size_t sort_size = 0, scan_size = 0, cache_sort_size = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, sort_size, input.p, sorted.p, positions.p, sorted_positions.p, cap));
    check(cub::DeviceScan::InclusiveSum(nullptr, scan_size, flags.p, scan.p, cap));
    check(cub::DeviceRadixSort::SortPairs(nullptr, cache_sort_size, keys.p, sorted_keys.p, positions.p, sorted_positions.p, cap));
    temp_bytes = std::max({sort_size, scan_size, cache_sort_size});
    temp = std::make_unique<Buffer<unsigned char>>(temp_bytes);
    if (nhot) check(cudaMemcpy(hot.p, hot_, size_t(nhot) * sizeof(int64_t), cudaMemcpyHostToDevice));
    if (cache_storage) {
      check(cudaMemset(tags.p, 0xff, size_t(sets) * kWays * sizeof(int64_t)));
      check(cudaMemset(scores.p, 0, size_t(sets) * kWays * sizeof(U64)));
    }
  }
  EgPlanView view() { return {unique.p, blocks.p, inverse.p, first.p, hot_slots.p, offsets.p, count.p, error.p}; }
  void validate(int n) {
    check(cudaSetDevice(device));
    if (n < 0 || n > capacity) throw std::runtime_error("component capacity exceeded");
  }
  void plan(const int64_t* device_rows, int n, cudaStream_t stream) {
    validate(n);
    check(cudaMemsetAsync(count.p, 0, sizeof(int), stream));
    check(cudaMemsetAsync(error.p, 0, sizeof(int), stream));
    if (!n) return;
    if (device_rows != input.p) check(cudaMemcpyAsync(input.p, device_rows, size_t(n) * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
    int grid = (n + 255) / 256;
    init_indices<<<grid, 256, 0, stream>>>(input.p, positions.p, n, start, rows, error.p);
    check(cub::DeviceRadixSort::SortPairs(temp->p, temp_bytes, input.p, sorted.p, positions.p, sorted_positions.p, n, 0, 64, stream));
    mark_unique<<<grid, 256, 0, stream>>>(sorted.p, flags.p, n);
    check(cub::DeviceScan::InclusiveSum(temp->p, temp_bytes, flags.p, scan.p, n, stream));
    emit_plan<<<grid, 256, 0, stream>>>(sorted.p, sorted_positions.p, flags.p, scan.p, n, start, hot.p, nhot, view());
    check(cudaGetLastError());
  }
};

template<class F> int guarded(F f) {
  try { f(); last_error.clear(); return 0; }
  catch (const std::exception& e) { last_error = e.what(); return -1; }
}
Context& context(void* p) {
  if (!p) throw std::runtime_error("closed/null component handle");
  return *static_cast<Context*>(p);
}
uint64_t context_bytes(const Context& c) {
  uint64_t bytes = 0;
#define CB(name) bytes += c.name.count*sizeof(*c.name.p);
  CB(input) CB(sorted) CB(unique) CB(blocks) CB(hot) CB(tags)
  CB(positions) CB(sorted_positions) CB(flags) CB(scan) CB(inverse) CB(first)
  CB(hot_slots) CB(offsets) CB(count) CB(error) CB(hits) CB(begins) CB(ends)
  CB(keys) CB(sorted_keys) CB(scores) CB(records) CB(cache_data) CB(query_output)
  CB(disk_blocks) CB(bf16)
#undef CB
  return bytes + c.temp_bytes;
}
template<class T> void to_host(T* out, const T* in, int n, cudaStream_t stream) {
  if (n) check(cudaMemcpyAsync(out, in, size_t(n) * sizeof(T), cudaMemcpyDeviceToHost, stream));
}
void upload_rows(Context& c, const int64_t* rows, int n) {
  c.validate(n);
  for (int i = 0; i < n; ++i)
    if (rows[i] < c.start || rows[i] - c.start >= c.rows) throw std::runtime_error("row outside table");
  if (n) check(cudaMemcpyAsync(c.input.p, rows, size_t(n) * sizeof(int64_t), cudaMemcpyHostToDevice, c.io.s));
}
}  // namespace

extern "C" const char* eg_last_error() { return last_error.c_str(); }
extern "C" void* eg_create(int device, int cap, int64_t start, int64_t rows,
                            const int64_t* hot, int nhot, int sets) {
  void* result = nullptr;
  guarded([&] {
    if (cap < 1 || cap > (1 << 20) || sets < 1 || sets > (1 << 24) || nhot < 0 ||
        start < 0 || rows < 0 || rows > INT64_MAX - start)
      throw std::runtime_error("invalid component configuration");
    for (int i = 0; i < nhot; ++i)
      if (hot[i] < start || hot[i] - start >= rows || (i && hot[i - 1] >= hot[i]))
        throw std::runtime_error("hot IDs must be sorted, unique and in range");
    check(cudaSetDevice(device));
    result = new Context(device, cap, start, rows, hot, nhot, sets);
  });
  return result;
}
extern "C" int eg_destroy(void* handle) {
  return guarded([&] {
    if (!handle) return;
    auto& c = context(handle); check(cudaSetDevice(c.device));
    check(cudaStreamSynchronize(c.io.s)); check(cudaStreamSynchronize(c.compute.s));
    // External device-plan streams must already be drained by their owner.
    delete &c;
  });
}
extern "C" int eg_plan_device(void* handle, const int64_t* rows, int n, void* stream, EgPlanView* view) {
  return guarded([&] { auto& c = context(handle); c.plan(rows, n, reinterpret_cast<cudaStream_t>(stream)); *view = c.view(); });
}
extern "C" int eg_plan_host(void* handle, const int64_t* rows, int n, int64_t* unique,
                             int* inverse, int* first, int* hot, int64_t* blocks, int* offsets, int* count) {
  return guarded([&] {
    auto& c = context(handle); upload_rows(c, rows, n); c.plan(c.input.p, n, c.io.s);
    int error = 0;
    to_host(count, c.count.p, 1, c.io.s); to_host(&error, c.error.p, 1, c.io.s);
    check(cudaStreamSynchronize(c.io.s));
    if (error) throw std::runtime_error("GPU planner rejected input");
    to_host(unique, c.unique.p, *count, c.io.s); to_host(inverse, c.inverse.p, n, c.io.s);
    to_host(first, c.first.p, *count, c.io.s); to_host(hot, c.hot_slots.p, *count, c.io.s);
    to_host(blocks, c.blocks.p, *count, c.io.s); to_host(offsets, c.offsets.p, *count, c.io.s);
    check(cudaStreamSynchronize(c.io.s));
  });
}
extern "C" int eg_dequant_host(void* handle, const unsigned char* records, int unique_count,
                                const int* inverse, int n, uint16_t* output) {
  return guarded([&] {
    auto& c = context(handle); c.validate(n); c.validate(unique_count);
    for (int i = 0; i < n; ++i) if (inverse[i] < 0 || inverse[i] >= unique_count) throw std::runtime_error("invalid inverse index");
    if (!n) return;
    check(cudaMemcpyAsync(c.records.p, records, size_t(unique_count) * kRecord, cudaMemcpyHostToDevice, c.io.s));
    check(cudaMemcpyAsync(c.inverse.p, inverse, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, c.io.s));
    c.ready.record(c.io.s); c.ready.wait(c.compute.s);
    dequant_scatter<<<n, 256, 0, c.compute.s>>>(c.records.p, c.inverse.p, nullptr, kRecord, n, c.bf16.p);
    check(cudaGetLastError()); to_host(output, c.bf16.p, n * 256, c.compute.s);
    check(cudaStreamSynchronize(c.compute.s));  // Host test observation only.
  });
}
extern "C" int eg_dequant_blocks_host(void* handle, const unsigned char* blocks, int block_count,
                                       const int* indices, const int* offsets, int n, uint16_t* output) {
  return guarded([&] {
    auto& c = context(handle); c.validate(n); c.validate(block_count);
    for (int i = 0; i < n; ++i)
      if (indices[i] < 0 || indices[i] >= block_count ||
          (offsets[i] != 0 && offsets[i] != 264 && offsets[i] != 528))
        throw std::runtime_error("invalid packed-block address");
    if (!n) return;
    check(cudaMemcpyAsync(c.disk_blocks.p, blocks, size_t(block_count) * 1024, cudaMemcpyHostToDevice, c.io.s));
    check(cudaMemcpyAsync(c.inverse.p, indices, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, c.io.s));
    check(cudaMemcpyAsync(c.offsets.p, offsets, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, c.io.s));
    c.ready.record(c.io.s); c.ready.wait(c.compute.s);
    dequant_scatter<<<n, 256, 0, c.compute.s>>>(c.disk_blocks.p, c.inverse.p, c.offsets.p, 1024, n, c.bf16.p);
    check(cudaGetLastError()); to_host(output, c.bf16.p, n * 256, c.compute.s);
    check(cudaStreamSynchronize(c.compute.s));
  });
}
extern "C" int eg_cache_query_host(void* handle, const int64_t* rows, int n, int* hits, unsigned char* output) {
  return guarded([&] {
    auto& c = context(handle); upload_rows(c, rows, n); if (!n) return;
    cache_query<<<n, kWays, 0, c.io.s>>>(c.input.p, n, c.sets, c.tags.p, c.cache_data.p, c.hits.p, c.query_output.p);
    check(cudaGetLastError()); to_host(hits, c.hits.p, n, c.io.s);
    to_host(output, c.query_output.p, n * kRecord, c.io.s); check(cudaStreamSynchronize(c.io.s));
  });
}
extern "C" int eg_cache_commit_host(void* handle, const int64_t* rows, const unsigned char* records, int n) {
  return guarded([&] {
    auto& c = context(handle); upload_rows(c, rows, n); if (!n) return;
    if (c.clock > ULLONG_MAX - n) throw std::runtime_error("cache logical clock exhausted");
    check(cudaMemcpyAsync(c.records.p, records, size_t(n) * kRecord, cudaMemcpyHostToDevice, c.io.s));
    check(cudaMemsetAsync(c.begins.p, 0, size_t(c.sets) * sizeof(int), c.io.s));
    check(cudaMemsetAsync(c.ends.p, 0, size_t(c.sets) * sizeof(int), c.io.s));
    commit_keys<<<(n + 255) / 256, 256, 0, c.io.s>>>(c.input.p, c.keys.p, c.positions.p, n, c.sets);
    check(cub::DeviceRadixSort::SortPairs(c.temp->p, c.temp_bytes, c.keys.p, c.sorted_keys.p, c.positions.p, c.sorted_positions.p, n, 0, 64, c.io.s));
    commit_ranges<<<(n + 255) / 256, 256, 0, c.io.s>>>(c.sorted_keys.p, n, c.begins.p, c.ends.p);
    cache_commit<<<c.sets, kWays, 0, c.io.s>>>(c.input.p, c.records.p, c.sorted_positions.p, c.begins.p, c.ends.p, c.tags.p, c.scores.p, c.cache_data.p, c.clock);
    check(cudaGetLastError()); check(cudaStreamSynchronize(c.io.s)); c.clock += n;
  });
}

#include "policy.cuh"
#include "pipeline.cuh"
#include "sector_pipeline.cuh"
#include "v2_pipeline.cuh"

// Graph-replayed timestamps. GPU counter prevents capture-time Python events
// from being mistaken for per-replay measurements.
__global__ void model_clock_mark(unsigned long long* count,unsigned long long* rows,
                                 unsigned capacity,unsigned label) {
  unsigned long long i=atomicAdd(count,1ull),t;
  asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));
  if(i<capacity){rows[i*2]=label;rows[i*2+1]=t;}
}
extern "C" int eg_model_clock(void* count,void* rows,unsigned capacity,unsigned label,void* stream) {
 model_clock_mark<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(static_cast<unsigned long long*>(count),static_cast<unsigned long long*>(rows),capacity,label);
 return int(cudaGetLastError());
}
