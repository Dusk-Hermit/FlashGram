// Independent partitioned policies. S3-FIFO design: https://s3fifo.com/.
// One warp owns metadata in shared memory, copying records cooperatively.
namespace {
__device__ __forceinline__ void policy_copy_record(unsigned char* out,const unsigned char* in,int bytes,int lane) {
  if(bytes%16==0) {
    for(int k=lane;k<bytes/16;k+=32) reinterpret_cast<uint4*>(out)[k]=reinterpret_cast<const uint4*>(in)[k];
  } else {
    for(int k=lane;k<bytes/8;k+=32) reinterpret_cast<U64*>(out)[k]=reinterpret_cast<const U64*>(in)[k];
  }
}
struct PolicyView {
  int sets, ways, algorithm;
  int64_t *tags, *ghost;
  U64 *ages, *epochs;
  unsigned char *frequency, *segment, *data;
  int *hands, *ghost_count;
  int record_bytes;
};
struct PolicyStore {
  int sets, ways, algorithm, record_bytes;
  Buffer<int64_t> tags, ghost;
  Buffer<U64> ages, epochs;
  Buffer<unsigned char> frequency, segment, data;
  Buffer<int> hands, ghost_count;
  PolicyStore(int sets_, int ways_, int algorithm_, int record_bytes_=kRecord)
      : sets(sets_), ways(ways_), algorithm(algorithm_), record_bytes(record_bytes_), tags(size_t(sets)*ways),
        ghost(size_t(sets)*ways), ages(size_t(sets)*ways), epochs(sets),
        frequency(size_t(sets)*ways), segment(size_t(sets)*ways),
        data(size_t(sets)*ways*record_bytes), hands(sets), ghost_count(sets) {
    reset();
  }
  void reset() {
    if(!sets) return;
    check(cudaMemset(tags.p, 0xff, size_t(sets)*ways*8));
    check(cudaMemset(ghost.p, 0xff, size_t(sets)*ways*8));
    check(cudaMemset(ages.p, 0, size_t(sets)*ways*8));
    check(cudaMemset(epochs.p, 0, size_t(sets)*8));
    check(cudaMemset(frequency.p, 0, size_t(sets)*ways));
    check(cudaMemset(segment.p, 0, size_t(sets)*ways));
    check(cudaMemset(hands.p, 0, size_t(sets)*4));
    check(cudaMemset(ghost_count.p, 0, size_t(sets)*4));
  }
  PolicyView view() { return {sets, ways, algorithm, tags.p, ghost.p, ages.p,
      epochs.p, frequency.p, segment.p, data.p, hands.p, ghost_count.p, record_bytes}; }
  uint64_t bytes() const { return uint64_t(sets)*ways*(record_bytes+8+8+8+1+1) + uint64_t(sets)*16; }
};
// V2 LRU specialization: metadata lives in lane-private registers, and tag,
// empty-slot and minimum-age selection use warp reductions instead of a
// lane-0 serial scan. Set ownership still serializes conflicting updates.
template<int LaneSlots>
__global__ void policy_commit_lru(PolicyView p,const int64_t* rows,
                                  const unsigned char* input,const int* order,
                                  const int* begin,const int* end,int* error,
                                  const int* active,const int* active_count) {
  if(int(blockIdx.x)>=*active_count || *error) return;
  int set=active[blockIdx.x],lane=threadIdx.x;
  size_t base=size_t(set)*p.ways;
  int64_t tags[LaneSlots]; U64 ages[LaneSlots];
  #pragma unroll
  for(int k=0;k<LaneSlots;++k) { int way=lane+32*k;
    tags[k]=way<p.ways?p.tags[base+way]:-1;
    ages[k]=way<p.ways?p.ages[base+way]:0;
  }
  U64 epoch=p.epochs[set];
  for(int j=begin[set];j<end[set];++j) {
    if(epoch>ULLONG_MAX-(8ull*p.ways+8)) { if(!lane) atomicCAS(error,0,1); return; }
    int event=order[j],found=INT_MAX,empty=INT_MAX,old=INT_MAX; U64 age=ULLONG_MAX;
    int64_t row=rows[event];
    #pragma unroll
    for(int k=0;k<LaneSlots;++k) { int way=lane+32*k; if(way>=p.ways) continue;
      if(tags[k]==row) found=min(found,way);
      if(tags[k]<0) empty=min(empty,way);
      else if(ages[k]<age || (ages[k]==age && way<old)) { age=ages[k]; old=way; }
    }
    for(int distance=16;distance;distance>>=1) {
      found=min(found,__shfl_xor_sync(0xffffffff,found,distance));
      empty=min(empty,__shfl_xor_sync(0xffffffff,empty,distance));
      U64 other_age=__shfl_xor_sync(0xffffffff,age,distance);
      int other=__shfl_xor_sync(0xffffffff,old,distance);
      if(other_age<age || (other_age==age && other<old)) { age=other_age; old=other; }
    }
    int chosen=found!=INT_MAX?found:empty!=INT_MAX?empty:old;
    ++epoch;
    #pragma unroll
    for(int k=0;k<LaneSlots;++k) if(chosen==lane+32*k) { tags[k]=row; ages[k]=epoch; }
    policy_copy_record(p.data+(base+chosen)*p.record_bytes,input+size_t(event)*p.record_bytes,p.record_bytes,lane);
    __syncwarp();
  }
  #pragma unroll
  for(int k=0;k<LaneSlots;++k) { int way=lane+32*k;
    if(way<p.ways) { p.tags[base+way]=tags[k]; p.ages[base+way]=ages[k]; }
  }
  if(!lane) p.epochs[set]=epoch;
}
__global__ void policy_query(PolicyView p, const int64_t* rows, int n,
                              int* hits, unsigned char* output, int* error = nullptr) {
  int i = blockIdx.x, lane = threadIdx.x;
  if (i >= n) return;
  if (rows[i] < 0 || rows[i] == INT64_MAX) {
    if (!lane) { hits[i] = -1; if (error) atomicExch(error, 1); }
    for (int b = lane; b < p.record_bytes; b += 32) output[size_t(i)*p.record_bytes+b] = 0;
    return;
  }
  size_t base = size_t(bucket(rows[i], p.sets))*p.ways;
  int found = p.ways;
  for (int way = lane; way < p.ways; way += 32)
    if (p.tags[base+way] == rows[i]) found = min(found, way);
  for (int d = 16; d; d >>= 1) found = min(found, __shfl_xor_sync(0xffffffff, found, d));
  if (!lane) hits[i] = found < p.ways;
  auto* out_words = reinterpret_cast<uint64_t*>(output)+size_t(i)*(p.record_bytes/8);
  auto* in_words = reinterpret_cast<const uint64_t*>(p.data);
  for (int b = lane; b < p.record_bytes/8; b += 32)
    out_words[b] = found < p.ways ? in_words[(base+found)*(p.record_bytes/8)+b] : 0;
}
__device__ int policy_oldest(int ways, const int64_t* tags, const U64* ages,
                               const unsigned char* segment, int filter) {
  int found = -1;
  for (int i = 0; i < ways; ++i)
    if (tags[i] >= 0 && (filter < 0 || segment[i] == filter) &&
        (found < 0 || ages[i] < ages[found])) found = i;
  return found;
}
__device__ int policy_count(int ways, const int64_t* tags, const unsigned char* seg, int filter) {
  int n = 0;
  for (int i = 0; i < ways; ++i) n += tags[i] >= 0 && seg[i] == filter;
  return n;
}
__device__ int policy_warp_oldest(int ways,const int64_t* tags,const U64* ages,
                                const unsigned char* segment,int filter,int exclude=-1) {
  int best=INT_MAX; U64 age=ULLONG_MAX;
  for(int i=threadIdx.x;i<ways;i+=32) {
    if(i!=exclude && tags[i]>=0 && (filter<0 || segment[i]==filter) &&
       (ages[i]<age || (ages[i]==age && i<best))) { best=i; age=ages[i]; }
  }
  for(int d=16;d;d>>=1) {
    U64 other_age=__shfl_xor_sync(0xffffffff,age,d);
    int other=__shfl_xor_sync(0xffffffff,best,d);
    if(other_age<age || (other_age==age && other<best)) { best=other; age=other_age; }
  }
  return best==INT_MAX?-1:best;
}
__global__ void policy_commit(PolicyView p, const int64_t* rows,
                               const unsigned char* input, const int* order,
                               const int* begin, const int* end, int* error,
                               const int* active_sets, const int* active_count) {
  __shared__ int64_t tags[256], ghost[256];
  __shared__ U64 ages[256], epoch;
  __shared__ unsigned char freq[256], seg[256];
  __shared__ int chosen, hand, ghosts;
  if (int(blockIdx.x) >= *active_count) return;
  int set = active_sets[blockIdx.x], lane = threadIdx.x;
  if (begin[set] == end[set]) return;
  if (atomicAdd(error, 0)) return;
  size_t base = size_t(set)*p.ways;
  for (int i = lane; i < p.ways; i += 32) {
    tags[i] = p.tags[base+i]; ghost[i] = p.ghost[base+i]; ages[i] = p.ages[base+i];
    freq[i] = p.frequency[base+i]; seg[i] = p.segment[base+i];
  }
  if (!lane) { epoch = p.epochs[set]; hand = p.hands[set]; ghosts = p.ghost_count[set]; }
  __syncwarp();
  for (int j = begin[set]; j < end[set]; ++j) {
    int event = order[j];
    int64_t row = rows[event];
    int match=INT_MAX,empty=INT_MAX,protected_count=0;
    for(int i=lane;i<p.ways;i+=32) {
      if(tags[i]==row) match=min(match,i);
      if(tags[i]<0) empty=min(empty,i);
      protected_count+=tags[i]>=0 && seg[i]==1;
    }
    for(int d=16;d;d>>=1) {
      match=min(match,__shfl_xor_sync(0xffffffff,match,d));
      empty=min(empty,__shfl_xor_sync(0xffffffff,empty,d));
      protected_count+=__shfl_xor_sync(0xffffffff,protected_count,d);
    }
    if(match==INT_MAX) match=-1;
    if(empty==INT_MAX) empty=-1;
    bool promote=match>=0 && seg[match]==0;
    int oldest=-1,probation=-1,protected_victim=-1,clock_distance=p.ways;
    if(match<0 && empty<0 && p.algorithm<=1)
      oldest=policy_warp_oldest(p.ways,tags,ages,seg,-1);
    if(p.algorithm==3) {
      if(match<0 && empty<0) probation=policy_warp_oldest(p.ways,tags,ages,seg,0);
      protected_victim=policy_warp_oldest(p.ways,tags,ages,seg,1,match);
    }
    if(match<0 && empty<0 && p.algorithm==2) {
      for(int offset=lane;offset<p.ways;offset+=32)
        if(!freq[(hand+offset)%p.ways]) clock_distance=min(clock_distance,offset);
      for(int d=16;d;d>>=1)
        clock_distance=min(clock_distance,__shfl_xor_sync(0xffffffff,clock_distance,d));
      for(int offset=lane;offset<clock_distance;offset+=32) freq[(hand+offset)%p.ways]=0;
      __syncwarp();
    }
    // Shuffle rendezvous does not order shared-memory reads against lane 0's
    // following metadata writes on independently scheduled architectures.
    __syncwarp();
    if (!lane) {
      chosen = -1;
      // Leave ample counter space for this event's bounded reinsertions.
      if (epoch > ULLONG_MAX - (8ull*p.ways+8)) atomicExch(error, 1);
      else {
        int small = max(1, p.ways/10), protected_size = max(1, p.ways*4/5);
        if (match >= 0) {
          chosen = match;
          if (p.algorithm == 0) ages[match] = ++epoch;
          else if (p.algorithm == 2) freq[match] = 1;
          else if (p.algorithm == 3) {
            seg[match] = 1; ages[match] = ++epoch;
            if (protected_count + int(promote) > protected_size) {
              int demote = protected_victim;
              seg[demote] = 0; ages[demote] = ++epoch;
            }
          } else if (p.algorithm == 4) freq[match] = min(3, int(freq[match])+1);
        } else {
          int segment = 0;
          if (p.algorithm == 4) for (int g = 0; g < ghosts; ++g) if (ghost[g] == row) {
            for (int k = g; k+1 < ghosts; ++k) ghost[k] = ghost[k+1];
            --ghosts; segment = 1; break;
          }
          if (empty < 0) {
            if (p.algorithm <= 1) empty = oldest;
            else if (p.algorithm == 2) {
              empty=(hand+(clock_distance==p.ways?0:clock_distance))%p.ways;
              hand=(empty+1)%p.ways;
            } else if (p.algorithm == 3) {
              empty = probation<0?protected_victim:probation;
            } else for (int k = 0; k < 6*p.ways+1; ++k) {
              int candidate;
              if (policy_count(p.ways, tags, seg, 0) >= small || !policy_count(p.ways, tags, seg, 1)) {
                candidate = policy_oldest(p.ways, tags, ages, seg, 0);
                if (freq[candidate] > 1) {
                  seg[candidate] = 1; freq[candidate] = 0; ages[candidate] = ++epoch; continue;
                }
                if (ghosts == p.ways-small) {
                  for (int g = 0; g+1 < ghosts; ++g) ghost[g] = ghost[g+1];
                  --ghosts;
                }
                ghost[ghosts++] = tags[candidate];
              } else {
                candidate = policy_oldest(p.ways, tags, ages, seg, 1);
                if (freq[candidate]) { --freq[candidate]; ages[candidate] = ++epoch; continue; }
              }
              empty = candidate; break;
            }
          }
          if (empty < 0) atomicExch(error, 2);
          else {
            chosen = empty; tags[empty] = row; ages[empty] = ++epoch;
            freq[empty] = p.algorithm == 2; seg[empty] = segment;
          }
        }
      }
    }
    __syncwarp();
    if(chosen>=0) policy_copy_record(p.data+(base+chosen)*p.record_bytes,input+size_t(event)*p.record_bytes,p.record_bytes,lane);
    __syncwarp();
  }
  for (int i = lane; i < p.ways; i += 32) {
    p.tags[base+i] = tags[i]; p.ghost[base+i] = ghost[i]; p.ages[base+i] = ages[i];
    p.frequency[base+i] = freq[i]; p.segment[base+i] = seg[i];
  }
  if (!lane) { p.epochs[set] = epoch; p.hands[set] = hand; p.ghost_count[set] = ghosts; }
}
__global__ void policy_ranges(const U64* keys, int n, int* begin, int* end,
                              int* active_sets, int* active_count) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= n) return;
  unsigned set = unsigned(keys[i] >> 32);
  if (i == 0 || (keys[i-1] >> 32) != set) {
    begin[set] = i;
    active_sets[atomicAdd(active_count, 1)] = set;
  }
  if (i == n-1 || (keys[i+1] >> 32) != set) end[set] = i+1;
}
void launch_policy_commit(Context& c, PolicyStore& p, int n, cudaStream_t stream) {
  if (!n) return;
  // Reuse first/count scratch only AFTER planner consumption. Launch by event
  // upper bound, not total cache sets (critical for tiny decode / large cache).
  check(cudaMemsetAsync(c.count.p, 0, 4, stream));
  commit_keys<<<(n+255)/256, 256, 0, stream>>>(c.input.p, c.keys.p, c.positions.p, n, c.sets);
  check(cub::DeviceRadixSort::SortPairs(c.temp->p, c.temp_bytes, c.keys.p, c.sorted_keys.p,
      c.positions.p, c.sorted_positions.p, n, 0, 64, stream));
  policy_ranges<<<(n+255)/256, 256, 0, stream>>>(c.sorted_keys.p, n, c.begins.p, c.ends.p, c.first.p, c.count.p);
  policy_commit<<<std::min(n, c.sets), 32, 0, stream>>>(p.view(), c.input.p, c.records.p,
      c.sorted_positions.p, c.begins.p, c.ends.p, c.error.p, c.first.p, c.count.p);
  check(cudaGetLastError());
}
struct PolicyHarness {
  Context c;
  PolicyStore store;
  PolicyHarness(int device, int cap, int sets, int ways, int algorithm)
      : c(device, cap, 0, INT64_MAX, nullptr, 0, sets, false), store(sets, ways, algorithm) {}
};
// Synthetic fully-resident fixture only, outside every measured query/commit.
// Invert bucket's bijection to obtain unique, valid tags for every set/way.
__global__ void policy_seed_fixture(PolicyView p,int* error) {
  size_t slot=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  size_t count=size_t(p.sets)*p.ways;
  if(slot>=count) return;
  size_t set=slot/p.ways,way=slot%p.ways;
  U64 mixed=set+way*size_t(p.sets),row=0;
  int attempt=0;
  do {
    U64 v=mixed ^ (mixed>>33);
    v*=0x4f74430c22a54005ull; // inverse of 0xff51afd7ed558ccd modulo 2^64
    row=v ^ (v>>33);
    if(row<U64(INT64_MAX)) break;
    mixed+=count;
  } while(++attempt<65536);
  if(attempt==65536 || bucket(int64_t(row),p.sets)!=set) {
    atomicCAS(error,0,1); return;
  }
  p.tags[slot]=int64_t(row);p.ages[slot]=way+1;
  p.frequency[slot]=0;p.segment[slot]=0;p.ghost[slot]=-1;
  for(int b=0;b<kRecord;++b) p.data[slot*kRecord+b]=b<256?unsigned(row%113)+1:127;
  if(!way) {p.epochs[set]=p.ways;p.hands[set]=0;p.ghost_count[set]=0;}
}
}
extern "C" int eg_policy_seed_fixture(void* handle,void* stream) {
  return guarded([&] {
    if(!handle) throw std::runtime_error("closed policy fixture");
    auto& h=*static_cast<PolicyHarness*>(handle);check(cudaSetDevice(h.c.device));
    auto s=static_cast<cudaStream_t>(stream);
    check(cudaMemsetAsync(h.c.error.p,0,4,s));
    size_t count=size_t(h.store.sets)*h.store.ways;
    policy_seed_fixture<<<(count+255)/256,256,0,s>>>(h.store.view(),h.c.error.p);
    check(cudaGetLastError());
  });
}
extern "C" void* eg_policy_open(int device, int cap, int sets, int ways, int algorithm) {
  void* result = nullptr;
  guarded([&] {
    if (cap < 1 || cap > (1<<20) || sets < 1 || sets > (1<<24) || ways < 2 || ways > 256 || algorithm < 0 || algorithm > 4)
      throw std::runtime_error("invalid policy configuration");
    check(cudaSetDevice(device)); result = new PolicyHarness(device, cap, sets, ways, algorithm);
  });
  return result;
}
extern "C" int eg_policy_query(void* handle, const int64_t* rows, int n,
                                  int* hits, unsigned char* records, float* ms) {
  return guarded([&] {
    if (!handle) throw std::runtime_error("closed policy");
    auto& p = *static_cast<PolicyHarness*>(handle); auto& c = p.c;
    upload_rows(c, rows, n);
    cudaEvent_t a{}, b{}; check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    try {
      check(cudaEventRecord(a, c.io.s));
      if (n) policy_query<<<n, 32, 0, c.io.s>>>(p.store.view(), c.input.p, n, c.hits.p, c.query_output.p);
      check(cudaGetLastError()); check(cudaEventRecord(b, c.io.s));
      to_host(hits, c.hits.p, n, c.io.s); to_host(records, c.query_output.p, n*kRecord, c.io.s);
      check(cudaStreamSynchronize(c.io.s)); check(cudaEventElapsedTime(ms, a, b));
    } catch (...) { cudaEventDestroy(a); cudaEventDestroy(b); throw; }
    cudaEventDestroy(a); cudaEventDestroy(b);
  });
}
extern "C" int eg_policy_commit(void* handle, const int64_t* rows,
                                   const unsigned char* records, int n, float* ms) {
  return guarded([&] {
    if (!handle) throw std::runtime_error("closed policy");
    auto& p = *static_cast<PolicyHarness*>(handle); auto& c = p.c;
    upload_rows(c, rows, n);
    if (n) check(cudaMemcpyAsync(c.records.p, records, size_t(n)*kRecord, cudaMemcpyHostToDevice, c.io.s));
    check(cudaMemsetAsync(c.error.p, 0, 4, c.io.s));
    cudaEvent_t a{}, b{}; check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    try {
      check(cudaEventRecord(a, c.io.s)); launch_policy_commit(c, p.store, n, c.io.s);
      check(cudaEventRecord(b, c.io.s));
      int error = 0; to_host(&error, c.error.p, 1, c.io.s);
      check(cudaStreamSynchronize(c.io.s)); check(cudaEventElapsedTime(ms, a, b));
      if (error) throw std::runtime_error("policy bounded progress/counter failure");
    } catch (...) { cudaEventDestroy(a); cudaEventDestroy(b); throw; }
    cudaEventDestroy(a); cudaEventDestroy(b);
  });
}
extern "C" int eg_policy_close(void* handle) {
  return guarded([&] {
    if (!handle) return;
    auto& p = *static_cast<PolicyHarness*>(handle); check(cudaSetDevice(p.c.device));
    check(cudaStreamSynchronize(p.c.io.s)); delete &p;
  });
}
namespace {
__global__ void policy_validate(const int64_t* rows, int n, int* error) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < n && (rows[i] < 0 || rows[i] == INT64_MAX)) atomicExch(error, 1);
}
}
extern "C" int eg_policy_device_commit(void* handle, const int64_t* rows,
                                         const unsigned char* records, int n, void* stream) {
  return guarded([&] {
    if (!handle || (n && (!rows || !records))) throw std::runtime_error("invalid policy device input");
    auto& p = *static_cast<PolicyHarness*>(handle); auto& c = p.c;
    c.validate(n); auto s = reinterpret_cast<cudaStream_t>(stream);
    check(cudaMemsetAsync(c.error.p, 0, 4, s));
    if (n) {
      check(cudaMemcpyAsync(c.input.p, rows, size_t(n)*8, cudaMemcpyDeviceToDevice, s));
      check(cudaMemcpyAsync(c.records.p, records, size_t(n)*kRecord, cudaMemcpyDeviceToDevice, s));
      policy_validate<<<(n+255)/256, 256, 0, s>>>(c.input.p, n, c.error.p);
      launch_policy_commit(c, p.store, n, s);
    }
    check(cudaGetLastError());
  });
}
extern "C" int eg_policy_device_query(void* handle, const int64_t* rows, int n,
                                        int* hits, unsigned char* records, void* stream) {
  return guarded([&] {
    if (!handle || (n && (!rows || !hits || !records || (reinterpret_cast<uintptr_t>(records)&7) ||
                          (reinterpret_cast<uintptr_t>(rows)&7) || (reinterpret_cast<uintptr_t>(hits)&3))))
      throw std::runtime_error("invalid/alignment policy device query");
    auto& p = *static_cast<PolicyHarness*>(handle); auto& c = p.c;
    c.validate(n); auto s = reinterpret_cast<cudaStream_t>(stream);
    check(cudaMemsetAsync(c.error.p, 0, 4, s));
    if (n) policy_query<<<n, 32, 0, s>>>(p.store.view(), rows, n, hits, records, c.error.p);
    check(cudaGetLastError());
  });
}
extern "C" int eg_policy_status_pointer(void* handle, void** error) {
  return guarded([&] {
    if (!handle) throw std::runtime_error("closed policy");
    *error = static_cast<PolicyHarness*>(handle)->c.error.p;
  });
}
extern "C" int eg_policy_memory(void* handle, uint64_t* bytes) {
  return guarded([&] {
    if (!handle) throw std::runtime_error("closed policy");
    auto& p = *static_cast<PolicyHarness*>(handle);
    bytes[0] = context_bytes(p.c); bytes[1] = p.store.bytes(); bytes[2] = bytes[0]+bytes[1];
  });
}
