// Included by components.cu: reuse the independently tested cache/dequant kernels.
// Serialized CPU planner coordinator, NOT a device-only scheduling implementation.
namespace {
__global__ void pipeline_hot(const int* slots, const unsigned char* hot,
                             int n, unsigned char* records) {
  int i = blockIdx.x, b = threadIdx.x;
  if (i < n && slots[i] >= 0)
    for (; b < 33; b += blockDim.x)
      reinterpret_cast<uint64_t*>(records)[size_t(i)*33+b] = reinterpret_cast<const uint64_t*>(hot)[size_t(slots[i])*33+b];
}
__global__ void pipeline_extract(const unsigned char* blocks, int stride,
                                 const int* destinations, const int* indices,
                                 const int* offsets, int n, unsigned char* records) {
  int i = blockIdx.x, b = threadIdx.x;
  if (i < n)
    for (; b < 33; b += blockDim.x)
      reinterpret_cast<uint64_t*>(records)[size_t(destinations[i])*33+b] =
          reinterpret_cast<const uint64_t*>(blocks+size_t(indices[i])*stride+offsets[i])[b];
}
__global__ void pipeline_order(const int64_t* unique, const unsigned char* records,
                               const int* order, int n, int64_t* rows,
                               unsigned char* ordered) {
  int i = blockIdx.x, b = threadIdx.x;
  if (i >= n) return;
  if (!b) rows[i] = unique[order[i]];
  for (; b < 33; b += blockDim.x)
    reinterpret_cast<uint64_t*>(ordered)[size_t(i)*33+b] = reinterpret_cast<const uint64_t*>(records)[size_t(order[i])*33+b];
}

struct PipelineOutput {
  std::unique_ptr<Buffer<uint16_t>> allocation;
  uint16_t* data;
  engram::CudaEventDependency ready;
  cudaEvent_t consumed{};
  cudaStream_t consumer{};
  U64 generation = 0;
  int state = 0, references = 0;
  Buffer<int> scatter_positions;
  std::vector<int> host_scatter;
  bool copied = false;
  explicit PipelineOutput(uint16_t* external, int capacity)
      : data(external), scatter_positions(capacity), host_scatter(capacity) {
    if (!data) { allocation = std::make_unique<Buffer<uint16_t>>(size_t(capacity)*256); data = allocation->p; }
    check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
  }
  ~PipelineOutput() { cudaEventDestroy(consumed); }
  bool retired() {
    if (state == 0) return true;
    if (state != 4) return false;
    auto rc = cudaEventQuery(consumed);
    if (rc == cudaSuccess) { state = 0; return true; }
    if (rc != cudaErrorNotReady) check(rc);
    return false;
  }
};
struct Pipeline {
  Context c;
  std::unique_ptr<PolicyStore> store;
  Buffer<unsigned char> hot_data;
  Buffer<int> destinations, indices, stage_offsets, order;
  std::vector<std::unique_ptr<PipelineOutput>> outputs;
  // Never overwrite host async-copy sources until the whole batch retires.
  std::vector<int> host_dest, host_indices, host_offsets, host_order, slots, inverse;
  std::vector<int64_t> unique;
  std::vector<int64_t> hot_ids;
  std::vector<bool> filled;
  int state = 0; // Workspace: 0 idle, 1 building, 5 poisoned. Outputs have separate leases.
  int active = 0;
  U64 serial = 0;
  int used = 0, references = 0;
  Pipeline(int device, int cap, int64_t start, int64_t rows, const int64_t* hot,
           const unsigned char* data, int nhot, int sets)
      : c(device, cap, start, rows, hot, nhot, sets, false),
        store(std::make_unique<PolicyStore>(sets, 32, 0)), hot_data(size_t(nhot) * kRecord),
        destinations(cap), indices(cap), stage_offsets(cap), order(cap),
        host_dest(cap), host_indices(cap), host_offsets(cap), hot_ids(hot, hot + nhot) {
    outputs.emplace_back(std::make_unique<PipelineOutput>(c.bf16.p, cap));
    if (nhot) check(cudaMemcpy(hot_data.p, data, size_t(nhot) * kRecord, cudaMemcpyHostToDevice));
  }
  void select() { check(cudaSetDevice(c.device)); }
  bool retired() {
    if (state != 0) return false;
    bool done = true;
    for (auto& output : outputs) done &= output->retired();
    auto b = cudaStreamQuery(c.io.s);
    if (b != cudaSuccess && b != cudaErrorNotReady) check(b);
    return done && b == cudaSuccess;
  }
  int available() {
    if (state != 0) return 0;
    int n = 0;
    for (auto& output : outputs) n += output->retired();
    return n;
  }
  PipelineOutput& output(U64 generation) {
    for (auto& output : outputs)
      if (output->generation == generation && generation) return *output;
    throw std::runtime_error("stale pipeline generation");
  }
};
Pipeline& pipeline(void* handle) {
  if (!handle) throw std::runtime_error("closed pipeline");
  auto& p = *static_cast<Pipeline*>(handle); p.select(); return p;
}
}

extern "C" void* eg_pipeline_open(int device, int cap, int64_t start, int64_t rows,
                                  const int64_t* hot, const unsigned char* data,
                                  int nhot, int sets) {
  void* result = nullptr;
  guarded([&] {
    if (cap < 1 || cap > (1 << 20) || sets < 1 || sets > (1 << 24) || nhot < 0 ||
        start < 0 || rows < 0 || rows > INT64_MAX - start || (nhot && (!hot || !data)))
      throw std::runtime_error("invalid pipeline configuration");
    for (int i = 0; i < nhot; ++i)
      if (hot[i] < start || hot[i] - start >= rows || (i && hot[i - 1] >= hot[i]))
        throw std::runtime_error("invalid pipeline hot IDs");
    check(cudaSetDevice(device));
    result = new Pipeline(device, cap, start, rows, hot, data, nhot, sets);
  });
  return result;
}

extern "C" int eg_pipeline_configure_policy(void* handle, int ways, int algorithm) {
  return guarded([&] {
    auto& p = pipeline(handle);
    if (p.state != 0 || p.c.clock || ways < 2 || ways > 256 || algorithm < 0 || algorithm > 4)
      throw std::runtime_error("policy may only be configured before first commit");
    p.store = std::make_unique<PolicyStore>(p.c.sets, ways, algorithm);
  });
}
extern "C" int eg_pipeline_configure_outputs(void* handle, int slots) {
  return guarded([&] {
    auto& p = pipeline(handle);
    if (p.state != 0 || p.serial || slots < 1 || slots > 4)
      throw std::runtime_error("output slots must be configured before first batch");
    while (int(p.outputs.size()) < slots)
      p.outputs.emplace_back(std::make_unique<PipelineOutput>(nullptr, p.c.capacity));
    if (int(p.outputs.size()) != slots) throw std::runtime_error("cannot shrink output pool");
  });
}
extern "C" int eg_pipeline_available(void* handle, int* count) {
  return guarded([&] { *count = pipeline(handle).available(); });
}
extern "C" int eg_pipeline_use_io_stream(void* handle, void* stream) {
  return guarded([&] {
    auto& p = pipeline(handle);
    if (p.state != 0 || p.serial || !stream) throw std::runtime_error("IO stream must be selected before first batch");
    p.c.io.adopt(reinterpret_cast<cudaStream_t>(stream));
  });
}

extern "C" int eg_pipeline_begin(void* handle, const int64_t* unique, int n,
                                 const int* hot_slots, const int* inverse, int references,
                                 int* host_hits) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& c = p.c;
    if (!p.available()) throw std::runtime_error("pipeline backpressure: output lease outstanding");
    c.validate(n); c.validate(references);
    for (int i = 0; i < n; ++i) {
      if (unique[i] < c.start || unique[i] - c.start >= c.rows ||
          (i && unique[i - 1] >= unique[i]) || hot_slots[i] < -1 || hot_slots[i] >= c.nhot)
        throw std::runtime_error("invalid pipeline plan");
      auto found = std::lower_bound(p.hot_ids.begin(), p.hot_ids.end(), unique[i]);
      int expected = found != p.hot_ids.end() && *found == unique[i]
          ? int(found - p.hot_ids.begin()) : -1;
      if (hot_slots[i] != expected) throw std::runtime_error("pipeline hot mapping mismatch");
    }
    for (int i = 0; i < references; ++i)
      if (inverse[i] < 0 || inverse[i] >= n) throw std::runtime_error("invalid pipeline inverse");
    // One assembly workspace/cache owner, multiple immutable output leases.
    // Drain only workspace use, never a previous batch's compute consumer.
    check(cudaStreamSynchronize(c.io.s));
    if (p.serial) {
      int previous_error = 0;
      check(cudaMemcpy(&previous_error, c.error.p, 4, cudaMemcpyDeviceToHost));
      if (previous_error) { p.state = 5; throw std::runtime_error("previous GPU cache commit failed; pipeline poisoned"); }
    }
    for (int i = 0; i < int(p.outputs.size()); ++i) if (p.outputs[i]->retired()) { p.active = i; break; }
    p.outputs[p.active]->state = 1;
    p.unique.assign(unique, unique + n); p.slots.assign(hot_slots, hot_slots + n);
    p.inverse.assign(inverse, inverse + references);
    p.filled.assign(n, false); p.used = 0; p.references = references; p.state = 1;
    try {
      check(cudaMemsetAsync(c.error.p, 0, 4, c.io.s));
      if (n) {
        check(cudaMemcpyAsync(c.unique.p, p.unique.data(), size_t(n) * 8, cudaMemcpyHostToDevice, c.io.s));
        check(cudaMemcpyAsync(c.hot_slots.p, p.slots.data(), size_t(n) * 4, cudaMemcpyHostToDevice, c.io.s));
        policy_query<<<n, 32, 0, c.io.s>>>(p.store->view(), c.unique.p, n, c.hits.p, c.query_output.p);
        pipeline_hot<<<n, 32, 0, c.io.s>>>(c.hot_slots.p, p.hot_data.p, n, c.query_output.p);
        to_host(host_hits, c.hits.p, n, c.io.s);
      }
      // CPU sees hit metadata only; embedding records remain on GPU.
      check(cudaGetLastError()); check(cudaStreamSynchronize(c.io.s));
      for (int i = 0; i < n; ++i) p.filled[i] = hot_slots[i] >= 0 || host_hits[i];
    } catch (...) { p.state = 5; throw; }
  });
}

extern "C" int eg_pipeline_stream(void* handle, void** stream) {
  return guarded([&] { auto& p = pipeline(handle); *stream = p.c.io.s; });
}
extern "C" int eg_pipeline_stage(void* handle, const unsigned char* blocks, int count,
                                 int stride, const int* dest, const int* indices,
                                 const int* offsets, int n) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& c = p.c;
    if (p.state != 1) throw std::runtime_error("pipeline is not building");
    if (!blocks || (reinterpret_cast<uintptr_t>(blocks)&7) || count < 1 || stride != 1024 || n < 1 || n > c.capacity - p.used)
      throw std::runtime_error("invalid pipeline staging view");
    std::vector<bool> seen(p.unique.size(), false);
    for (int i = 0; i < n; ++i) {
      if (dest[i] < 0 || size_t(dest[i]) >= p.unique.size() || p.filled[dest[i]] || seen[dest[i]] ||
          indices[i] < 0 || indices[i] >= count ||
          (offsets[i] != 0 && offsets[i] != 264 && offsets[i] != 528))
        throw std::runtime_error("invalid/duplicate pipeline destination");
      seen[dest[i]] = true;
    }
    int base = p.used;
    for (int i = 0; i < n; ++i) {
      p.host_dest[base+i] = dest[i]; p.host_indices[base+i] = indices[i];
      p.host_offsets[base+i] = offsets[i];
    }
    try {
      check(cudaMemcpyAsync(p.destinations.p+base, p.host_dest.data()+base, size_t(n)*4, cudaMemcpyHostToDevice, c.io.s));
      check(cudaMemcpyAsync(p.indices.p+base, p.host_indices.data()+base, size_t(n)*4, cudaMemcpyHostToDevice, c.io.s));
      check(cudaMemcpyAsync(p.stage_offsets.p+base, p.host_offsets.data()+base, size_t(n)*4, cudaMemcpyHostToDevice, c.io.s));
      pipeline_extract<<<n, 32, 0, c.io.s>>>(blocks, stride, p.destinations.p+base,
          p.indices.p+base, p.stage_offsets.p+base, n, c.query_output.p);
      check(cudaGetLastError());
      for (int i = 0; i < n; ++i) p.filled[dest[i]] = true;
      p.used += n;
    } catch (...) { p.state = 5; throw; }
  });
}
extern "C" int eg_pipeline_finish(void* handle, const int* order, int n,
                                  void** output) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& c = p.c;
    if (p.state != 1) throw std::runtime_error("pipeline is not building");
    if (std::find(p.filled.begin(), p.filled.end(), false) != p.filled.end())
      throw std::runtime_error("pipeline has unresolved misses");
    int cold = 0; for (int slot : p.slots) cold += slot < 0;
    if (n != cold || c.clock > ULLONG_MAX - n) throw std::runtime_error("invalid pipeline commit size/clock");
    std::vector<bool> seen(p.unique.size(), false);
    for (int i = 0; i < n; ++i) {
      if (order[i] < 0 || size_t(order[i]) >= p.unique.size() ||
          p.slots[order[i]] >= 0 || seen[order[i]]) throw std::runtime_error("invalid pipeline commit order");
      seen[order[i]] = true;
    }
    p.host_order.assign(order, order + n);
    try {
      if (p.references) {
        check(cudaMemcpyAsync(c.inverse.p, p.inverse.data(), size_t(p.references)*4, cudaMemcpyHostToDevice, c.io.s));
        dequant_scatter<<<p.references, 256, 0, c.io.s>>>(c.query_output.p, c.inverse.p, nullptr, kRecord, p.references, p.outputs[p.active]->data);
      }
      check(cudaGetLastError());
      p.outputs[p.active]->ready.record(c.io.s); // Output immutable before cache replacement.
      if (n) {
        check(cudaMemcpyAsync(p.order.p, p.host_order.data(), size_t(n)*4, cudaMemcpyHostToDevice, c.io.s));
        pipeline_order<<<n, 32, 0, c.io.s>>>(c.unique.p, c.query_output.p, p.order.p, n, c.input.p, c.records.p);
        launch_policy_commit(c, *p.store, n, c.io.s);
      }
      check(cudaGetLastError()); c.clock += n;
      if (p.serial == ULLONG_MAX) throw std::runtime_error("pipeline generation exhausted");
      auto& slot = *p.outputs[p.active];
      slot.state = 2; slot.generation = ++p.serial; slot.references = p.references;
      slot.copied = false;
      *output = slot.data; p.state = 0;
    } catch (...) { p.state = 5; throw; }
  });
}
extern "C" int eg_pipeline_wait(void* handle, void* stream) {
  return guarded([&] {
    auto& p = pipeline(handle);
    auto& slot = *p.outputs[p.active];
    if (slot.state != 2) throw std::runtime_error("pipeline output not ready/already borrowed");
    slot.consumer = reinterpret_cast<cudaStream_t>(stream);
    slot.ready.wait(slot.consumer); slot.state = 3;
  });
}
extern "C" int eg_pipeline_release(void* handle, void* stream) {
  return guarded([&] {
    auto& p = pipeline(handle);
    auto& slot = *p.outputs[p.active];
    if (slot.state != 3 || slot.consumer != reinterpret_cast<cudaStream_t>(stream))
      throw std::runtime_error("pipeline release requires sole consumer stream");
    check(cudaEventRecord(slot.consumed, slot.consumer)); slot.state = 4;
  });
}
extern "C" int eg_pipeline_retired(void* handle, int* retired) {
  return guarded([&] { auto& p = pipeline(handle); *retired = p.retired(); });
}
extern "C" int eg_pipeline_abort(void* handle) {
  return guarded([&] {
    auto& p = pipeline(handle);
    if (p.state != 1) throw std::runtime_error("only an uncommitted building batch can abort");
    check(cudaStreamSynchronize(p.c.io.s)); p.outputs[p.active]->state = 0; p.state = 0;
  });
}
extern "C" int eg_pipeline_observe(void* handle, uint16_t* output) {
  return guarded([&] {
    auto& p = pipeline(handle);
    auto& slot = *p.outputs[p.active];
    if (slot.state != 2) throw std::runtime_error("observation requires unborrowed output");
    check(cudaStreamSynchronize(p.c.io.s));
    if (slot.references) check(cudaMemcpy(output, slot.data, size_t(slot.references)*512, cudaMemcpyDeviceToHost));
  });
}
extern "C" int eg_pipeline_wait_ticket(void* handle, U64 generation, void* stream) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& slot = p.output(generation);
    if (p.state == 5 || slot.state != 2) throw std::runtime_error("pipeline output not ready/already borrowed");
    slot.consumer = reinterpret_cast<cudaStream_t>(stream);
    slot.ready.wait(slot.consumer); slot.state = 3;
  });
}
extern "C" int eg_pipeline_release_ticket(void* handle, U64 generation, void* stream) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& slot = p.output(generation);
    if (slot.state != 3 || slot.consumer != reinterpret_cast<cudaStream_t>(stream))
      throw std::runtime_error("pipeline release requires sole consumer stream");
    check(cudaEventRecord(slot.consumed, slot.consumer)); slot.state = 4;
  });
}
extern "C" int eg_pipeline_retired_ticket(void* handle, U64 generation, int* retired) {
  return guarded([&] { *retired = pipeline(handle).output(generation).retired(); });
}
extern "C" int eg_pipeline_observe_ticket(void* handle, U64 generation, uint16_t* output) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& slot = p.output(generation);
    if (slot.state != 2) throw std::runtime_error("observation requires unborrowed output");
    // Test observation only. Does not wait for unrelated model consumers.
    check(cudaStreamSynchronize(p.c.io.s));
    if (slot.references) check(cudaMemcpy(output, slot.data, size_t(slot.references)*512, cudaMemcpyDeviceToHost));
  });
}
namespace {
__global__ void pipeline_scatter_output(const uint16_t* input, const int* positions,
                                        int n, uint16_t* output) {
  int row = blockIdx.x, col = threadIdx.x;
  if (row < n) output[size_t(positions[row])*256+col] = input[size_t(row)*256+col];
}
}
extern "C" int eg_pipeline_copy_into(void* handle, U64 generation, uint16_t* output,
                                      const int* positions, int n, int total, void* stream) {
  return guarded([&] {
    auto& p = pipeline(handle); auto& slot = p.output(generation);
    if (slot.state != 3 || slot.consumer != reinterpret_cast<cudaStream_t>(stream) || slot.copied ||
        !output || n != slot.references || total < n || total > p.c.capacity)
      throw std::runtime_error("invalid output copy lease/shape/stream");
    std::vector<bool> seen(total, false);
    for (int i = 0; i < n; ++i) {
      if (positions[i] < 0 || positions[i] >= total || seen[positions[i]])
        throw std::runtime_error("invalid output scatter positions");
      seen[positions[i]] = true; slot.host_scatter[i] = positions[i];
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (total) check(cudaMemsetAsync(output, 0, size_t(total)*512, s));
    if (n) {
      check(cudaMemcpyAsync(slot.scatter_positions.p, slot.host_scatter.data(), size_t(n)*4, cudaMemcpyHostToDevice, s));
      pipeline_scatter_output<<<n, 256, 0, s>>>(slot.data, slot.scatter_positions.p, n, output);
      check(cudaGetLastError());
    }
    slot.copied = true;
  });
}
extern "C" int eg_pipeline_memory(void* handle, uint64_t* bytes) {
  return guarded([&] {
    auto& p = pipeline(handle);
    bytes[0] = context_bytes(p.c);
    bytes[1] = p.hot_data.count;
    bytes[2] = p.store->bytes();
    bytes[3] = uint64_t(p.c.capacity)*4*sizeof(int);
    bytes[4] = uint64_t(p.outputs.size())*p.c.capacity*sizeof(int);
    for (auto& slot : p.outputs) if (slot->allocation) bytes[4] += slot->allocation->count*2;
    bytes[5] = bytes[0]+bytes[1]+bytes[2]+bytes[3]+bytes[4];
  });
}
extern "C" int eg_pipeline_close(void* handle) {
  return guarded([&] {
    if (!handle) return;
    auto& p = pipeline(handle);
    if (p.state != 0 || p.available() != int(p.outputs.size()))
      throw std::runtime_error("pipeline has outstanding lease or failed work");
    check(cudaStreamSynchronize(p.c.io.s)); delete &p;
  });
}
