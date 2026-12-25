// Original implementation of the parameterized V2 center-scale stage.
// No host-derived miss/read count, allocation or stream wait in plan/extract.
namespace {
struct SectorStage {
  int device, capacity, sectors, stride;
  int64_t start, rows;
  U64 base;
  Buffer<int64_t> keys, sorted, groups, input;
  Buffer<int> flags, scan, counts, count, error, input_count;
  Buffer<U64> lbas, ends;
  Buffer<unsigned char> staging, records;
  Buffer<uint16_t> bf16;
  std::unique_ptr<Buffer<unsigned char>> temp;
  size_t temp_bytes;
  bool planned=false;

  SectorStage(int dev, int cap, int64_t first, int64_t n, int b, U64 lba)
      : device(dev), capacity(cap), sectors(b), stride(((b*512+4095)/4096)*4096),
        start(first), rows(n), base(lba), keys(cap), sorted(cap), groups(cap),
        input(cap), flags(cap), scan(cap), counts(cap), count(1), error(1),
        input_count(1), lbas(cap), ends(cap), staging(size_t(cap)*stride),
        records(size_t(cap)*264), bf16(size_t(cap)*256) {
    size_t sort_bytes=0, scan_bytes=0;
    check(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, keys.p, sorted.p, cap));
    check(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, flags.p, scan.p, cap));
    temp_bytes=std::max(sort_bytes, scan_bytes);
    temp=std::make_unique<Buffer<unsigned char>>(temp_bytes);
  }
  EgSectorView view() {
    return {groups.p, reinterpret_cast<uint64_t*>(lbas.p), counts.p, count.p,
            error.p, staging.p, records.p, bf16.p, capacity, stride};
  }
};

// The source count is snapshotted once. Later kernels never depend on the
// caller retaining or reusing that counter (rows also copied in this kernel).
__global__ void sector_keys(const int64_t* rows, const int* count, int cap,
                            int64_t start, int64_t total, int b,
                            int64_t* input, int* input_count,
                            int64_t* keys, int* error) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  int n=*count;
  bool valid_count=n>=0 && n<=cap;
  if (i==0) {
    *input_count=valid_count ? n : 0;
    if (!valid_count) atomicExch(error, 1);
  }
  if (i>=cap) return;
  keys[i]=INT64_MAX;
  if (!valid_count || i>=n) return;
  int64_t r=rows[i];
  input[i]=r;
  // Avoid signed subtraction overflow for invalid negative/huge input rows.
  if (r<start || r>=start+total) { atomicExch(error, 2); return; }
  keys[i]=(r-start)/(2*b-1);
}

__global__ void sector_flags(const int64_t* sorted, int* flags, int cap) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<cap) flags[i]=sorted[i]!=INT64_MAX && (i==0 || sorted[i]!=sorted[i-1]);
}

__global__ void sector_groups(const int64_t* sorted, const int* flags,
                              const int* scan, int cap, const int* error,
                              int64_t* groups, int* count) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=cap) return;
  if (i==cap-1) *count=*error ? 0 : scan[i];
  if (!*error && flags[i]) groups[scan[i]-1]=sorted[i];
}

__device__ void sector_address(int64_t r, int b, int64_t& group,
                               int& payload, int& offset, int& scale_offset) {
  group=r/(2*b-1);
  int slot=int(r%(2*b-1)), center=b/2;
  if (slot<2*center) { payload=slot/2; offset=(slot%2)*256; }
  else if (slot==2*center) { payload=center; offset=0; }
  else { int s=slot-2*center-1; payload=center+1+s/2; offset=(s%2)*256; }
  scale_offset=256+slot*8;
}

__device__ int sector_find(const int64_t* groups, int n, int64_t key) {
  int lo=0, hi=n;
  while (lo<hi) { int mid=lo+(hi-lo)/2; if (groups[mid]<key) lo=mid+1; else hi=mid; }
  return lo;
}

__global__ void sector_intervals(const int64_t* rows, const int* n, int cap,
                                 int64_t start, int b, U64 base,
                                 const int64_t* groups, const int* count,
                                 U64* begins, U64* ends, const int* error) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=cap || i>=*n || *error) return;
  int64_t g; int payload, offset, scale;
  sector_address(rows[i]-start,b,g,payload,offset,scale);
  int slot=sector_find(groups,*count,g);
  int center=b/2;
  atomicMin(begins+slot,base+U64(g)*b+min(payload,center));
  atomicMax(ends+slot,base+U64(g)*b+max(payload,center));
}

__global__ void sector_counts(const U64* begins, const U64* ends, int* sizes,
                              const int* count, int cap, const int* error) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<cap) sizes[i]=(!*error && i<*count) ? int(ends[i]-begins[i])+1 : 0;
}

__global__ void sector_extract(const int64_t* rows, const int* n, int cap,
                               int64_t start, int b, U64 base, EgSectorView v,
                               const int* io_error) {
  int i=blockIdx.x, col=threadIdx.x;
  if (i>=cap || i>=*n || *v.error || *io_error) return;
  int64_t g; int payload, offset, scale;
  sector_address(rows[i]-start,b,g,payload,offset,scale);
  int slot=sector_find(v.groups,*v.read_count,g);
  U64 first=base+U64(g)*b;
  const unsigned char* buffer=v.staging+size_t(slot)*v.staging_stride;
  unsigned char value=buffer[size_t(first+payload-v.lbas[slot])*512+offset+col];
  unsigned char exponent=buffer[size_t(first+b/2-v.lbas[slot])*512+scale+col/32];
  v.records[size_t(i)*264+col]=value;
  if (col<8) v.records[size_t(i)*264+256+col]=
      buffer[size_t(first+b/2-v.lbas[slot])*512+scale+col];
  float factor=__uint_as_float(unsigned(exponent)<<23);
  v.bf16[size_t(i)*256+col]=__bfloat16_as_ushort(__float2bfloat16_rn(decode(value)*factor));
}

SectorStage& sector_stage(void* handle) {
  if (!handle) throw std::runtime_error("sector stage is closed");
  auto& s=*static_cast<SectorStage*>(handle);
  check(cudaSetDevice(s.device));
  return s;
}
}

extern "C" void* eg_sector_open(int device, int cap, int64_t start,
                                int64_t rows, int b, uint64_t lba) {
  void* result=nullptr;
  guarded([&] {
    if (cap<1 || cap>(1<<24) || b<2 || b>16 || start<0 || rows<0 || rows>INT64_MAX-start)
      throw std::runtime_error("invalid sector stage configuration");
    U64 units=U64(rows)/(2*b-1)+(rows%(2*b-1)!=0);
    // The codec's signed-byte-size limit is intentionally shared with Python.
    if (units>U64(INT64_MAX)/(b*512) || lba>ULLONG_MAX-units*b)
      throw std::runtime_error("sector stage table window overflows");
    check(cudaSetDevice(device));
    result=new SectorStage(device,cap,start,rows,b,lba);
  });
  return result;
}

extern "C" int eg_sector_plan(void* handle, const int64_t* rows,
                               const int* count, void* stream, EgSectorView* view) {
  return guarded([&] {
    auto& s=sector_stage(handle);
    if (!rows || !count || !view) throw std::runtime_error("null sector planner argument");
    auto st=static_cast<cudaStream_t>(stream);
    check(cudaMemsetAsync(s.error.p,0,sizeof(int),st));
    check(cudaMemsetAsync(s.lbas.p,255,size_t(s.capacity)*sizeof(U64),st));
    check(cudaMemsetAsync(s.ends.p,0,size_t(s.capacity)*sizeof(U64),st));
    int grid=(s.capacity+255)/256;
    sector_keys<<<grid,256,0,st>>>(rows,count,s.capacity,s.start,s.rows,s.sectors,
        s.input.p,s.input_count.p,s.keys.p,s.error.p);
    check(cub::DeviceRadixSort::SortKeys(s.temp->p,s.temp_bytes,s.keys.p,s.sorted.p,
                                        s.capacity,0,64,st));
    sector_flags<<<grid,256,0,st>>>(s.sorted.p,s.flags.p,s.capacity);
    check(cub::DeviceScan::InclusiveSum(s.temp->p,s.temp_bytes,s.flags.p,s.scan.p,s.capacity,st));
    sector_groups<<<grid,256,0,st>>>(s.sorted.p,s.flags.p,s.scan.p,s.capacity,s.error.p,
                                    s.groups.p,s.count.p);
    sector_intervals<<<grid,256,0,st>>>(s.input.p,s.input_count.p,s.capacity,s.start,
        s.sectors,s.base,s.groups.p,s.count.p,s.lbas.p,s.ends.p,s.error.p);
    sector_counts<<<grid,256,0,st>>>(s.lbas.p,s.ends.p,s.counts.p,s.count.p,s.capacity,s.error.p);
    check(cudaGetLastError());
    *view=s.view();
    s.planned=true;
  });
}

extern "C" int eg_sector_extract(void* handle, const int* io_error, void* stream) {
  return guarded([&] {
    auto& s=sector_stage(handle);
    if (!io_error || !s.planned) throw std::runtime_error("unplanned stage or null IO status pointer");
    sector_extract<<<s.capacity,256,0,static_cast<cudaStream_t>(stream)>>>(s.input.p,
        s.input_count.p,s.capacity,s.start,s.sectors,s.base,s.view(),io_error);
    check(cudaGetLastError());
  });
}

extern "C" int eg_sector_close(void* handle) {
  return guarded([&] { if (handle) { auto& s=sector_stage(handle); delete &s; } });
}
