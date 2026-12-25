// GPU-owned lookup and bounded staging. Policy store is serialized on the caller
// stream; read_only does not touch tags/recency/frequency/ghost metadata.
namespace {
// All pointers refer to immutable, device-resident indices retained by the caller.
struct CompactRows {
  const int *meta=nullptr, *directory=nullptr;
  const unsigned char *low=nullptr;
  const unsigned *packed=nullptr;
  int heads=0, groups=0;
  int unit_sectors=1;  // Legacy compact images have single-sector tail units.
};
struct V2Pipeline {
  int device, cap, bound, ntables, nhot, wave;
  int format, record_bytes, dimensions;
  const unsigned char* row_scales=nullptr; int64_t scale_first=0, scale_end=0;
  float global_scale;
  CompactRows compact;
  std::vector<EgV2Table> directory;
  Buffer<EgV2Table> tables;
  Buffer<int64_t> hot, rows, sorted, unique, group_keys, sorted_groups, groups;
  Buffer<int> positions, sorted_positions, flags, scan, inverse, bits, sources,
      input_count, unique_count, read_count, error, counts, disks, row_read,
      payload_offsets, scale_offsets, modes, input_modes, input_size, group_begin, group_end,token_phases;
  Buffer<U64> lbas, ends, commit_keys, sorted_commit_keys;
  Buffer<int> commit_order, sorted_commit_order, begins, finishes, active, active_count;
  Buffer<unsigned char> hot_data, records, staging;
  Buffer<uint16_t> output;
  PolicyStore cache;
  size_t temp_bytes=0;
  std::unique_ptr<Buffer<unsigned char>> temp;
  bool begun=false;
  bool warp_lru=true,small_sort=true;
  std::unique_ptr<Buffer<int>> hot_hash;
  int hot_hash_size=0;
  unsigned char* borrowed_staging=nullptr;
  std::unique_ptr<Buffer<U64>> profile, profile_state;
  int profile_capacity=0;
  std::unique_ptr<Buffer<U64>> draft_profile,draft_profile_state;
  bool draft_profile_active=false;
  std::unique_ptr<Buffer<int64_t>> draft_rows;
  std::unique_ptr<Buffer<unsigned char>> draft_records;
  std::unique_ptr<Buffer<int>> draft_count;
  std::unique_ptr<Buffer<U64>> draft_totals;

  const U64* profile_dispatch=nullptr;
  V2Pipeline(int dev,int n,const EgV2Table* t,int nt,const int64_t* h,
             const unsigned char* hd,int nh,int sets,int ways,int algo,int w,int fmt=0,float scale=1)
      : device(dev),cap(n),bound(n),ntables(nt),nhot(nh),wave(w),
        format(fmt),record_bytes(fmt==0?264:fmt==2?320:fmt==4?256:fmt==5?192:160),dimensions((fmt==0||fmt==4)?256:fmt==3?80:fmt==5?96:160),
        global_scale(scale),directory(t,t+nt),tables(nt),hot(nh),rows(n),
        sorted(n),unique(n),group_keys(n),sorted_groups(n),groups(n),positions(n),
        sorted_positions(n),flags(n),scan(n),inverse(n),bits(n),sources(n),
        input_count(1),unique_count(1),read_count(1),error(1),counts(n),disks(n),
        row_read(n),payload_offsets(n),scale_offsets(n),modes(n),input_modes(n),input_size(1),
        group_begin(n),group_end(n),token_phases(n),
        lbas(n),ends(n),commit_keys(n),sorted_commit_keys(n),commit_order(n),
        sorted_commit_order(n),begins(sets),finishes(sets),active(n),active_count(1),
        hot_data(size_t(nh)*record_bytes),records(size_t(n)*record_bytes),staging(size_t(w)*8192),
        output(size_t(n)*dimensions),cache(sets,ways,algo,record_bytes) {
    check(cudaMemcpy(tables.p,t,size_t(nt)*sizeof(*t),cudaMemcpyHostToDevice));
    if(nh) {
      check(cudaMemcpy(hot.p,h,size_t(nh)*8,cudaMemcpyHostToDevice));
      check(cudaMemcpy(hot_data.p,hd,size_t(nh)*record_bytes,cudaMemcpyHostToDevice));
    }
    size_t a=0,b=0,c=0;
    check(cub::DeviceRadixSort::SortPairs(nullptr,a,rows.p,sorted.p,positions.p,sorted_positions.p,n));
    check(cub::DeviceRadixSort::SortKeys(nullptr,b,group_keys.p,sorted_groups.p,n));
    check(cub::DeviceScan::InclusiveSum(nullptr,c,flags.p,scan.p,n));
    temp_bytes=std::max({a,b,c}); temp=std::make_unique<Buffer<unsigned char>>(temp_bytes);
  }
  EgV2View view() { return {unique.p,unique_count.p,inverse.p,bits.p,sources.p,
      reinterpret_cast<uint64_t*>(lbas.p),counts.p,disks.p,read_count.p,error.p,
      borrowed_staging?borrowed_staging:staging.p,records.p,output.p,bound,wave,8192}; }
};
__device__ int v2_table(const EgV2Table* tables,int n,int64_t row) {
  int lo=0,hi=n;
  while(lo<hi) { int m=lo+(hi-lo)/2; if(tables[m].row_start<=row) lo=m+1; else hi=m; }
  int t=lo-1;
  return t>=0 && row-tables[t].row_start<tables[t].row_count ? t : -1;
}
__global__ void v2_inputs(const int64_t* input,const int* count,const int* modes,int mode,
                          int cap,const EgV2Table* tables,int nt,int64_t* keys,
                          int* positions,int* stored_modes,int* input_count,int* error) {
  int i=blockIdx.x*blockDim.x+threadIdx.x, n=*count;
  bool valid=n>=0 && n<=cap;
  if(!i) { *input_count=valid?n:0; if(!valid) atomicExch(error,1); }
  if(i>=cap) return;
  keys[i]=INT64_MAX; positions[i]=i; stored_modes[i]=0;
  if(!valid || i>=n) return;
  int64_t row=input[i];
  if(row==-1) return; // Explicit upstream DEAD/TP-padding mask.
  int m=modes?modes[i]:mode;
  if(row<0 || v2_table(tables,nt,row)<0 || m<0 || m>2) { atomicExch(error,2); return; }
  keys[i]=row; stored_modes[i]=m;
}
__global__ void v2_unique(const int64_t* sorted,const int* order,const int* flags,
                          const int* scan,const int* modes,int cap,EgV2View v,
                          int* first) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=cap) return;
  if(i==cap-1) *v.unique_count=*v.error?0:scan[i];
  int p=order[i]; v.inverse[p]=-1;
  if(*v.error || sorted[i]==INT64_MAX) return;
  int u=scan[i]-1;
  v.inverse[p]=u;
  unsigned matches=__match_any_sync(__activemask(),u);
  unsigned mode=__reduce_or_sync(matches,1u<<modes[p]);
  if((threadIdx.x%32)==__ffs(matches)-1) atomicOr(v.mode_bits+u,int(mode));
  if(flags[i]) { v.unique_rows[u]=sorted[i]; first[u]=p; }
}
template<class Key> __device__ void v2_bitonic(Key& key,int& position) {
  int lane=threadIdx.x;
  for(int k=2;k<=32;k*=2) for(int j=k/2;j;j/=2) {
    Key other=__shfl_xor_sync(0xffffffff,key,j);
    int other_position=__shfl_xor_sync(0xffffffff,position,j);
    bool greater=key>other || (key==other && position>other_position);
    bool less=key<other || (key==other && position<other_position);
    bool take_min=((lane&k)==0)==((lane&j)==0);
    if((take_min && greater) || (!take_min && less)) { key=other; position=other_position; }
  }
}
__global__ void v2_small_unique(const int64_t* rows,const int* modes,EgV2View v,int* first) {
  int lane=threadIdx.x,position=lane;
  int64_t row=lane<v.capacity?rows[lane]:INT64_MAX;
  v2_bitonic(row,position);
  int64_t previous=__shfl_up_sync(0xffffffff,row,1);
  bool valid=lane<v.capacity && row!=INT64_MAX && !*v.error;
  bool start=valid && (!lane || row!=previous);
  unsigned starts=__ballot_sync(0xffffffff,start);
  int index=__popc(starts & (0xffffffffu>>(31-lane)))-1;
  unsigned valid_lanes=__ballot_sync(0xffffffff,valid);
  if(!lane) *v.unique_count=__popc(starts);
  if(lane<v.capacity) v.inverse[position]=valid?index:-1;
  if(valid) {
    unsigned matches=__match_any_sync(valid_lanes,index);
    unsigned mode=__reduce_or_sync(matches,1u<<modes[position]);
    if(lane==__ffs(matches)-1) atomicOr(v.mode_bits+index,int(mode));
    if(start) { v.unique_rows[index]=row; first[index]=position; }
  }
}
__global__ void v2_small_groups(const int64_t* keys,EgV2View v,
                               int64_t* sorted,int* order,int64_t* groups,
                               int* begin,int* end) {
  int lane=threadIdx.x,position=lane;
  int64_t key=lane<v.capacity?keys[lane]:INT64_MAX;
  v2_bitonic(key,position);
  int64_t previous=__shfl_up_sync(0xffffffff,key,1),next=__shfl_down_sync(0xffffffff,key,1);
  bool valid=lane<v.capacity && key!=INT64_MAX && !*v.error;
  unsigned starts=__ballot_sync(0xffffffff,valid && (!lane || previous!=key));
  int index=__popc(starts & (0xffffffffu>>(31-lane)))-1;
  if(!lane) *v.read_count=__popc(starts);
  if(lane<v.capacity) { sorted[lane]=key; order[lane]=position; }
  if(valid) {
    if(!lane || previous!=key) { groups[index]=key; begin[index]=lane; }
    if(lane==v.capacity-1 || next!=key) end[index]=lane+1;
  }
}
__global__ void v2_small_commits(const U64* keys,int cap,int* order,
                                int* begin,int* end,int* active,int* active_count) {
  int lane=threadIdx.x,position=lane;
  U64 key=lane<cap?keys[lane]:ULLONG_MAX;
  v2_bitonic(key,position);
  U64 previous=__shfl_up_sync(0xffffffff,key,1),next=__shfl_down_sync(0xffffffff,key,1);
  bool valid=lane<cap && key!=ULLONG_MAX;
  bool start=valid && (!lane || previous>>32!=key>>32);
  unsigned starts=__ballot_sync(0xffffffff,start);
  int index=__popc(starts & (0xffffffffu>>(31-lane)))-1;
  if(!lane) *active_count=__popc(starts);
  if(lane<cap) order[lane]=position;
  if(valid) {
    int set=int(key>>32);
    if(start) { begin[set]=lane; active[index]=set; }
    if(lane==cap-1 || next>>32!=key>>32) end[set]=lane+1;
  }
}
// Four cooperative warps per CTA. No full-table or full-cache traversal.
__global__ void v2_hot_hash_build(const int64_t* hot,int n,int* slots,int size) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  int position=bucket(hot[i],size);
  while(atomicCAS(slots+position,0,i+1)!=0) position=(position+1)&(size-1);
}
__global__ void v2_lookup(EgV2View v,PolicyView cache,const int64_t* hot,
                          const unsigned char* hot_data,int nh,
                          const EgV2Table* tables,int nt,int64_t* group_keys,int* order,
                          const int* hot_hash,int hash_size,const int64_t* draft_rows,
                          const unsigned char* draft_records,const int* draft_count,U64* target_stage_hits) {
  int lane=threadIdx.x%32, u=blockIdx.x*4+threadIdx.x/32;
  if(u>=v.capacity) return;
  if(!lane) { group_keys[u]=INT64_MAX; order[u]=u; }
  if(u>=*v.unique_count || *v.error) return;
  int64_t row=v.unique_rows[u]; int h=0;
  if(!lane) {
    if(hash_size) {
      h=nh; int position=bucket(row,hash_size);
      for(int i=0;i<hash_size;++i) {
        int slot=hot_hash[position];
        if(!slot) break;
        if(hot[slot-1]==row) { h=slot-1; break; }
        position=(position+1)&(hash_size-1);
      }
    } else {
      int hi=nh; while(h<hi) { int m=h+(hi-h)/2; if(hot[m]<row) h=m+1; else hi=m; }
    }
  }
  h=__shfl_sync(0xffffffff,h,0);
  const unsigned char* source=nullptr; int kind=2;
  if(h<nh && hot[h]==row) { source=hot_data+size_t(h)*cache.record_bytes; kind=0; }
  else if(cache.sets && !(v.mode_bits[u]&1)) {
    size_t base=size_t(bucket(row,cache.sets))*cache.ways;
    int way=cache.ways;
    for(int w=lane;w<cache.ways;w+=32) if(cache.tags[base+w]==row) way=min(way,w);
    for(int d=16;d;d>>=1) way=min(way,__shfl_xor_sync(0xffffffff,way,d));
    if(way<cache.ways) { source=cache.data+(base+way)*cache.record_bytes; kind=1; }
  }
  if(!source && draft_count && !(v.mode_bits[u]&1)) {
    int at=0, n=*draft_count;
    if(!lane) {
      int hi=n;
      while(at<hi) { int m=at+(hi-at)/2; if(draft_rows[m]<row) at=m+1; else hi=m; }
    }
    at=__shfl_sync(0xffffffff,at,0);
    if(at<n && draft_rows[at]==row) {
      source=draft_records+size_t(at)*cache.record_bytes;kind=3;
    }
  }
  if(source) {
    policy_copy_record(v.records+size_t(u)*cache.record_bytes,source,cache.record_bytes,lane);
  } else if(!lane) {
    int t=v2_table(tables,nt,row); const auto& table=tables[t];
    int per=table.sectors==1?512/cache.record_bytes:2*table.sectors-1;
    group_keys[u]=table.group_base+(row-table.row_start)/per;
  }
  if(!lane) { v.sources[u]=kind;if(kind==3 && target_stage_hits)atomicAdd(target_stage_hits,1ULL); }
}
// Cache tags, hash buckets and the inverse scatter stay in logical row space.
__global__ void v2_compact_keys(EgV2View v, CompactRows idx, int bytes,
                                int64_t* keys, int* offsets, int* scales) {
  int u=blockIdx.x*blockDim.x+threadIdx.x;
  if(u>=v.capacity || u>=*v.unique_count || *v.error || v.sources[u]!=2) return;
  int r=int(v.unique_rows[u]), first=0, last=idx.heads;
  while(first+1<last) {
    int m=(first+last)/2;
    if(idx.meta[8*m+1]<=r) first=m; else last=m;
  }
  const int* hdr=idx.meta+8*first;
  int local=r-hdr[1];
  const int rows_per_unit=idx.unit_sectors*512/bytes;
  const int units_per_group=idx.unit_sectors==1 ? 1 : (8+rows_per_unit-1)/rows_per_unit;
  if(local>=hdr[0]) {
    // Rows beyond the shared column prefix are always packed into this layer's tail.
    int selected=idx.directory[hdr[2]+(hdr[0]+255)/256];
    int tail=hdr[7]+local-selected-8*idx.groups;
    keys[u]=int64_t(idx.groups)*units_per_group+tail/rows_per_unit;
    offsets[u]=(tail%rows_per_unit)*bytes; scales[u]=0;
    return;
  }
  int bucket=hdr[2]+local/256;
  int a=idx.directory[bucket], b=idx.directory[bucket+1], end=b;
  const unsigned char* low=idx.low+hdr[3];
  while(a<b) {
    int mid=a+(b-a)/2;
    if(low[mid]<(local&255)) a=mid+1; else b=mid;
  }
  scales[u]=0;
  if(a<end && low[a]==(local&255)) {
    unsigned group=a;
    if(first%8) {
      U64 bit=U64(a)*hdr[5];
      const unsigned* word=idx.packed+hdr[4]+bit/32;
      unsigned shift=bit%32;
      group=word[0]>>shift;
      if(shift+hdr[5]>32) group|=word[1]<<(32-shift);
      group&=(1u<<hdr[5])-1;
    }
    int head=first%8;
    int slice=idx.unit_sectors==1 ? 0 : head/rows_per_unit;
    keys[u]=int64_t(hdr[6]+group)*units_per_group+slice;
    offsets[u]=(head-slice*rows_per_unit)*bytes;
  } else {
    int tail=hdr[7]+local-a-8*idx.groups;
    keys[u]=int64_t(idx.groups)*units_per_group+tail/rows_per_unit;
    offsets[u]=(tail%rows_per_unit)*bytes;
  }
}

__global__ void v2_compact_intervals(EgV2View v, EgV2Table table, int groups,
                                     int bytes, int unit_sectors, const int64_t* keys,
                                     const int64_t* sorted, int* row_read) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=v.capacity || *v.error) return;
  if(i<*v.unique_count && v.sources[i]==2)
    row_read[i]=sector_find(sorted,*v.read_count,keys[i]);
  if(i>=*v.read_count) return;
  int64_t g=sorted[i];
  int stride=(8*bytes+511)/512;
  U64 sector=g<groups?U64(g)*stride:U64(groups)*stride+U64(g-groups);
  int count=g<groups?stride:1;
  if(unit_sectors==4) { sector=U64(g)*4; count=4; }
  U64 relative=table.base_lba-table.window_first+sector;
  if(relative>=table.window_count || count>table.window_count-relative) {
    atomicCAS(v.error,0,121); return;
  }
  v.lbas[i]=table.base_lba+sector; v.sector_counts[i]=count; v.disks[i]=table.disk;
}
__global__ void v2_group_ranges(const int64_t* keys,const int* scan,int cap,
                                int* begin,int* end) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=cap || keys[i]==INT64_MAX) return;
  int group=scan[i]-1;
  if(!i || keys[i-1]!=keys[i]) begin[group]=i;
  if(i==cap-1 || keys[i+1]!=keys[i]) end[group]=i+1;
}
__global__ void v2_intervals(EgV2View v,const EgV2Table* tables,int nt,
                             const int64_t* groups,U64* ends,int* row_read,
                             int* payload_offsets,int* scale_offsets,int record_bytes) {
  int u=blockIdx.x*blockDim.x+threadIdx.x;
  if(u>=v.capacity || u>=*v.unique_count || *v.error || v.sources[u]!=2) return;
  int t=v2_table(tables,nt,v.unique_rows[u]); const auto& table=tables[t];
  int64_t g; int p,o,s;
  if(table.sectors==1) {
    int64_t row=v.unique_rows[u]-table.row_start;
    g=row/(512/record_bytes); p=0; o=int(row%(512/record_bytes))*record_bytes; s=0;
  } else sector_address(v.unique_rows[u]-table.row_start,table.sectors,g,p,o,s);
  int slot=sector_find(groups,*v.read_count,table.group_base+g);
  row_read[u]=slot;
  U64 start=table.base_lba+U64(g)*table.sectors;
  atomicMin(reinterpret_cast<U64*>(v.lbas)+slot,start+min(p,table.sectors/2));
  atomicMax(ends+slot,start+max(p,table.sectors/2));
  atomicExch(v.disks+slot,table.disk);
  // Save byte offsets relative to the unit, adjusted after merged range exists.
  payload_offsets[u]=p*512+o; scale_offsets[u]=(table.sectors/2)*512+s;
}
__global__ void v2_adjust(EgV2View v,const EgV2Table* tables,int nt,const int* row_read,
                          int* payload_offsets,int* scale_offsets,int record_bytes) {
  int u=blockIdx.x*blockDim.x+threadIdx.x;
  if(u>=v.capacity || u>=*v.unique_count || *v.error || v.sources[u]!=2) return;
  const auto& t=tables[v2_table(tables,nt,v.unique_rows[u])];
  int per=t.sectors==1?512/record_bytes:2*t.sectors-1;
  U64 unit=t.base_lba+U64((v.unique_rows[u]-t.row_start)/per)*t.sectors;
  int shift=int(v.lbas[row_read[u]]-unit)*512;
  payload_offsets[u]-=shift; scale_offsets[u]-=shift;
}
__global__ void v2_extract(EgV2View v,const int* begin_rows,const int* end_rows,
                           const int* order,const int* payload,const int* scale,int begin,int record_bytes) {
  int read=begin+blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
  if(read>=v.capacity || read>=*v.read_count || *v.error) return;
  const auto* in=v.staging+size_t(blockIdx.x)*v.staging_stride;
  for(int j=begin_rows[read]+warp;j<end_rows[read];j+=4) {
    int u=order[j];
    int payload_bytes=record_bytes==264?256:record_bytes;
    // DS records alternate 16B alignment (264B stride); Qwen is uniformly aligned.
    if(record_bytes==264) {
      for(int k=lane;k<payload_bytes/8;k+=32)
        reinterpret_cast<U64*>(v.records+size_t(u)*record_bytes)[k]=reinterpret_cast<const U64*>(in+payload[u])[k];
    } else policy_copy_record(v.records+size_t(u)*record_bytes,in+payload[u],payload_bytes,lane);
    if(!lane && record_bytes==264) *reinterpret_cast<U64*>(v.records+size_t(u)*264+256)=
        *reinterpret_cast<const U64*>(in+scale[u]);
  }
}
__global__ void v2_mock(EgV2View v,int begin,const unsigned char* image,U64 bytes,
                       U64 first,int disk,int fail) {
  int i=begin+blockIdx.x;
  if(i>=v.capacity || i>=*v.read_count || *v.error || v.disks[i]!=disk) return;
  U64 lba=v.lbas[i],n=U64(v.sector_counts[i])*512;
  if(i==fail || lba<first || lba-first>bytes/512 || n>bytes-(lba-first)*512) {
    if(!threadIdx.x) atomicCAS(v.error,0,3); return;
  }
  auto* out=reinterpret_cast<uint4*>(v.staging+size_t(blockIdx.x)*v.staging_stride);
  auto* in=reinterpret_cast<const uint4*>(image+(lba-first)*512);
  for(int k=threadIdx.x;k<int(n/16);k+=blockDim.x) out[k]=in[k];
}
__global__ void v2_commit_keys(EgV2View v,const int* first,int sets,U64* keys,int* order) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=v.capacity) return;
  order[i]=i; keys[i]=ULLONG_MAX;
  if(!*v.error && i<*v.unique_count && v.sources[i]!=0 && (v.mode_bits[i]&4))
    keys[i]=(U64(bucket(v.unique_rows[i],sets))<<32)|unsigned(first[i]);
}
__global__ void v2_ranges(const U64* keys,int cap,int* begin,int* end,int* active,int* count) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=cap || keys[i]==ULLONG_MAX) return;
  int set=int(keys[i]>>32);
  if(!i || (keys[i-1]>>32)!=unsigned(set)) {
    begin[set]=i; active[atomicAdd(count,1)]=set;
  }
  if(i==cap-1 || (keys[i+1]>>32)!=unsigned(set)) end[set]=i+1;
}
__global__ void v2_output(EgV2View v,const int* count,uint16_t* target,int n,int format,int dimensions,int record_bytes,float scale,const unsigned char* row_scales,int64_t scale_first,int64_t scale_end) {
  int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
  if(i>=n || i>=*count || *v.error) return;
  int u=v.inverse[i];
  for(int col=lane;col<dimensions;col+=32) {
    float value=0;
    if(u>=0) { const unsigned char* r=v.records+size_t(u)*record_bytes;
      if(format==2 || format==3 || format==5) {
        target[size_t(i)*dimensions+col]=reinterpret_cast<const uint16_t*>(r)[col]; continue;
      }
      value=decode(r[col]);
      if(format==4) {
        int64_t row=v.unique_rows[u];
        if(!row_scales || row<scale_first || row>=scale_end) { atomicCAS(v.error,0,124); return; }
        value=isfinite(value)?value:0.0f;
        value*=__uint_as_float(unsigned(row_scales[(row-scale_first)*8+col/32])<<23);
      } else if(format==0) value*=__uint_as_float(unsigned(r[256+col/32])<<23);
      else value=__bfloat162float(__float2bfloat16_rn(value))*__bfloat162float(__float2bfloat16_rn(scale));
    }
    target[size_t(i)*dimensions+col]=__bfloat16_as_ushort(__float2bfloat16_rn(value));
  }
}
__global__ void v2_copy(EgV2View v,const int* count,uint16_t* out,int n,int words) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(*v.error || i>=n*words || i>=*count*words) return;
  reinterpret_cast<U64*>(out)[i]=reinterpret_cast<const U64*>(v.output)[i];
}
__global__ void v3_raw(EgV2View v,const int* count,unsigned char* out,int n,int width) {
  int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
  if(i>=n || i>=*count || *v.error) return;
  int u=v.inverse[i];
  auto* target=reinterpret_cast<uint4*>(out+size_t(i)*width);
  const auto* source=reinterpret_cast<const uint4*>(v.records);
  for(int k=lane;k<width/16;k+=32) target[k]=u<0?make_uint4(0,0,0,0):source[size_t(u)*(width/16)+k];
}
__global__ void v3_mask(int64_t* rows,int n,int64_t first,int64_t end) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n && (rows[i]<first || rows[i]>=end)) rows[i]=-1;
}
__global__ void v2_matrix(const void* indices,int bits,int tokens,int heads,int local,int head_start,
                          int64_t rs,int64_t cs,const EgV2Table* tables,int nt,
                          const int* phases,int active_tokens,int decode_tokens,int decode_mode,int prefill_mode,
                          int64_t* rows,int* modes,int* count) {
  int i=blockIdx.x*blockDim.x+threadIdx.x,n=tokens*local;
  if(!i) *count=n;
  if(i>=n) return;
  int token=i/local,col=head_start+i%local;
  int64_t row=-1;
  if(col<heads && token<active_tokens && (!phases || phases[token]>=0)) { int64_t p=token*rs+col*cs;
    row=bits==64?static_cast<const int64_t*>(indices)[p]:static_cast<const int32_t*>(indices)[p];
    if(row<0 || v2_table(tables,nt,row)<0) row=-1;
  }
  rows[i]=row; modes[i]=(phases ? phases[token]!=0 : token<decode_tokens) ? decode_mode : prefill_mode;
}
V2Pipeline& v2_pipeline(void* h) {
  if(!h) throw std::runtime_error("closed V2 pipeline");
  auto& p=*static_cast<V2Pipeline*>(h); check(cudaSetDevice(p.device)); return p;
}
template<int LaneSlots> void v2_launch_lru(V2Pipeline& p,cudaStream_t stream) {
  policy_commit_lru<LaneSlots><<<std::min(p.bound,p.cache.sets),32,0,stream>>>(p.cache.view(),
      p.unique.p,p.records.p,p.sorted_commit_order.p,p.begins.p,p.finishes.p,p.error.p,p.active.p,p.active_count.p);
}
constexpr int kProfileWidth=33;
__global__ void v2_profile_begin(U64* state,U64* records,int capacity,const U64* dispatch) {
  U64 slot=state[0]++; state[1]=slot;
  if(slot>=U64(capacity)) return;
  U64 now; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));
  records[slot*kProfileWidth]=now;
  records[slot*kProfileWidth+24]=dispatch?dispatch[0]:0;
  records[slot*kProfileWidth+25]=dispatch?dispatch[1]:0;
}
__global__ void v2_profile_mark(U64* state,U64* records,int capacity,int stage) {
  U64 slot=state[1]; if(slot>=U64(capacity)) return;
  U64 now; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));
  records[slot*kProfileWidth+stage]=now;
}
__global__ void v2_profile_counts(U64* state,U64* records,int capacity,EgV2View view,
                                 const int* inputs) {
  U64 slot=state[1]; if(slot>=U64(capacity)) return;
  unsigned counts[4]={0,0,0,0};
  unsigned refs[4]={0,0,0,0};
  for(int i=threadIdx.x;i<*inputs && i<view.capacity;i+=blockDim.x) {
    int u=view.inverse[i];
    if(u>=0 && u<*view.unique_count) { int src=view.sources[u]; if(src>=0 && src<4) ++refs[src]; }
  }
  for(int i=threadIdx.x;i<*view.unique_count;i+=blockDim.x)
    if(view.sources[i]>=0 && view.sources[i]<=2) ++counts[view.sources[i]];
  for(int i=threadIdx.x;i<*view.read_count;i+=blockDim.x) counts[3]+=view.sector_counts[i];
  __shared__ unsigned total[4], reference_total[4];
  if(threadIdx.x<4) { total[threadIdx.x]=0; reference_total[threadIdx.x]=0; }
  __syncthreads();
  for(int i=0;i<4;++i) { atomicAdd(total+i,counts[i]); atomicAdd(reference_total+i,refs[i]); }
  __syncthreads();
  if(!threadIdx.x) { auto* r=records+slot*kProfileWidth;
    r[16]=*inputs; r[17]=*view.unique_count; r[18]=*view.read_count; r[19]=*view.error;
    for(int i=0;i<4;++i) { r[20+i]=total[i]; r[26+i]=reference_total[i]; }
  }
}
__global__ void v2_profile_phases(U64* state,U64* records,int capacity,const int* phases,
                                 int active,int decodes) {
  U64 slot=state[1]; if(slot>=U64(capacity)) return;
  unsigned pre=0,dec=0;
  for(int i=threadIdx.x;i<active;i+=blockDim.x) {
    int phase=phases?phases[i]:(i<decodes?1:0);
    pre+=phase==0; dec+=phase>0;
  }
  for(int d=16;d;d>>=1) { pre+=__shfl_down_sync(0xffffffff,pre,d); dec+=__shfl_down_sync(0xffffffff,dec,d); }
  if(!threadIdx.x) { records[slot*kProfileWidth+14]=pre; records[slot*kProfileWidth+15]=dec; }
}
void profile_mark(V2Pipeline& p,int stage,cudaStream_t stream) {
  if(p.profile_capacity) {
    v2_profile_mark<<<1,1,0,stream>>>(p.profile_state->p,p.profile->p,p.profile_capacity,stage);
    check(cudaGetLastError());
  }
}
}
// Public ABI must be outside the anonymous implementation namespace.
extern "C" int eg_v2_profile_width() { return kProfileWidth; }
extern "C" int eg_v2_profile_enable(void* h,int capacity) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.begun || p.draft_count || capacity<1 || capacity>(1<<20)) throw std::runtime_error("invalid profile capacity/lifecycle");
    p.profile=std::make_unique<Buffer<U64>>(size_t(capacity)*kProfileWidth);
    p.profile_state=std::make_unique<Buffer<U64>>(2);
    check(cudaMemset(p.profile->p,0,size_t(capacity)*kProfileWidth*8));
    check(cudaMemset(p.profile_state->p,0,16)); p.profile_capacity=capacity;
  });
}
extern "C" int eg_v2_profile_mark(void* h,int stage,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(stage<1 || (stage>=16 && (stage<30 || stage>32))) throw std::runtime_error("invalid profile stage");
    profile_mark(p,stage,static_cast<cudaStream_t>(stream));
  });
}
extern "C" int eg_v2_profile_begin(void* h,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.profile_capacity) {
      v2_profile_begin<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(p.profile_state->p,
          p.profile->p,p.profile_capacity,p.profile_dispatch); check(cudaGetLastError());
    }
  });
}
extern "C" int eg_v2_profile_reset(void* h) {
  return guarded([&] { auto& p=v2_pipeline(h); check(cudaDeviceSynchronize());
    if(p.profile_capacity) {
      check(cudaMemset(p.profile_state->p,0,16));
      check(cudaMemset(p.profile->p,0,size_t(p.profile_capacity)*kProfileWidth*8));
    }
  });
}
extern "C" int eg_v2_profile_bind_dispatch(void* h,const uint64_t* metadata) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.begun || !p.profile_capacity || !metadata) throw std::runtime_error("dispatch binding requires initialized idle profiler");
    p.profile_dispatch=reinterpret_cast<const U64*>(metadata);
  });
}
extern "C" int eg_v2_profile_view(void* h,void** records,void** state,int* capacity) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!records || !state || !capacity) throw std::runtime_error("null profile view");
    *records=p.profile?p.profile->p:nullptr; *state=p.profile_state?p.profile_state->p:nullptr;
    *capacity=p.profile_capacity;
  });
}
static void* v3_open_impl(int device,int cap,const EgV2Table* tables,int nt,
 const int64_t* hot,const unsigned char* records,int nh,int sets,int ways,int algo,int wave,int fmt,float scale, CompactRows compact) {
  void* result=nullptr;
  guarded([&] {
    if(fmt<0 || fmt>5 || !(scale>0) || !std::isfinite(scale) ||
       cap<1 || cap>(1<<24) || !tables || nt<1 || nt>256 || nh<0 ||
       (nh && (!hot || !records)) || sets<0 || sets>(1<<24) || ways<2 || ways>256 ||
       algo<0 || algo>4 || wave<1 || wave>63) throw std::runtime_error("invalid V2 capacity/cache configuration");
    std::vector<EgV2Table> t(tables,tables+nt); int64_t end=0,group=0;
    int record_bytes=fmt==0?264:fmt==2?320:fmt==4?256:fmt==5?192:160;
    auto per=[&](const EgV2Table& x) { return fmt?512/record_bytes:2*x.sectors-1; };
    if(compact.meta && (!fmt || nt!=1 || t[0].row_start || (compact.heads<8 && !(compact.heads==1 && compact.groups==0 && compact.unit_sectors==4)) ||
       !compact.directory || !compact.packed || compact.groups<0 || !compact.low ||
       t[0].row_count>=INT_MAX || int64_t(compact.groups)*8>t[0].row_count))
      throw std::runtime_error("invalid compact row geometry");
    for(auto& x:t) {
      if(x.row_start<end || x.row_count<0 || x.row_count>INT64_MAX-x.row_start ||
         (fmt?x.sectors!=1:(x.sectors<2 || x.sectors>16)) || x.disk<0 || x.disk>255 ||
         !x.window_count || x.window_first>ULLONG_MAX-x.window_count || x.base_lba<x.window_first)
        throw std::runtime_error("invalid V2 table directory");
      U64 units=U64(x.row_count)/per(x)+(x.row_count%per(x)!=0);
      if(compact.meta) {
        U64 rest=x.row_count-U64(compact.groups)*8;
        if(compact.unit_sectors==4) {
          if(x.base_lba%4) throw std::runtime_error("compact 2 KiB base LBA is unaligned");
          int rows=2048/record_bytes;
          units=4*(U64(compact.groups)*((8+rows-1)/rows)+(rest+rows-1)/rows);
        } else {
          units=U64(compact.groups)*((8*record_bytes+511)/512)+(rest+per(x)-1)/per(x);
        }
      }
      if(units>U64(INT64_MAX-group) || units>ULLONG_MAX/x.sectors ||
         x.base_lba-x.window_first>x.window_count ||
         units*x.sectors>x.window_count-(x.base_lba-x.window_first))
        throw std::runtime_error("V2 table outside authorized namespace window");
      for(const auto& previous:t) {
        if(&previous==&x) break;
        U64 size=U64(previous.row_count)/per(previous)+(previous.row_count%per(previous)!=0);
        size*=previous.sectors;
        if(previous.disk==x.disk && size && units &&
           (previous.base_lba<=x.base_lba ? x.base_lba-previous.base_lba<size :
            previous.base_lba-x.base_lba<units*x.sectors))
          throw std::runtime_error("overlapping V2 table placement");
      }
      x.group_base=group; group+=int64_t(units); end=x.row_start+x.row_count;
    }
    for(int i=0;i<nh;++i) {
      bool found=false; for(auto& x:t) found |= hot[i]>=x.row_start && hot[i]-x.row_start<x.row_count;
      if((i && hot[i]<=hot[i-1]) || !found) throw std::runtime_error("invalid V2 sorted hot index");
    }
    check(cudaSetDevice(device)); result=new V2Pipeline(device,cap,t.data(),nt,hot,records,nh,sets,ways,algo,wave,fmt,scale);
    static_cast<V2Pipeline*>(result)->compact=compact;
  }); return result;
}
extern "C" void* eg_v3_open(int device,int cap,const EgV2Table* tables,int nt,
 const int64_t* hot,const unsigned char* records,int nh,int sets,int ways,int algo,int wave,int fmt,float scale) {
  return v3_open_impl(device,cap,tables,nt,hot,records,nh,sets,ways,algo,wave,fmt,scale,{});
}
extern "C" void* eg_v3_open_compact(int device,int cap,const EgV2Table* tables,int nt,
 const int64_t* hot,const unsigned char* records,int nh,int sets,int ways,int algo,int wave,int fmt,float scale,
 const int* meta,const int* directory,const unsigned char* low,const unsigned* packed,int heads,int groups) {
  return v3_open_impl(device,cap,tables,nt,hot,records,nh,sets,ways,algo,wave,fmt,scale,
                      {meta,directory,low,packed,heads,groups});
}
extern "C" void* eg_v3_open_compact_2k(int device,int cap,const EgV2Table* tables,int nt,
 const int64_t* hot,const unsigned char* records,int nh,int sets,int ways,int algo,int wave,int fmt,float scale,
 const int* meta,const int* directory,const unsigned char* low,const unsigned* packed,int heads,int groups) {
  return v3_open_impl(device,cap,tables,nt,hot,records,nh,sets,ways,algo,wave,fmt,scale,
                      {meta,directory,low,packed,heads,groups,4});
}
extern "C" void* eg_v2_open(int device,int cap,const EgV2Table* tables,int nt,
 const int64_t* hot,const unsigned char* records,int nh,int sets,int ways,int algo,int wave) {
  return eg_v3_open(device,cap,tables,nt,hot,records,nh,sets,ways,algo,wave,0,1);
}
// Startup-only seeding: host copies/waits are forbidden in serving, allowed here.
extern "C" int eg_v3_preload(void* h,const int64_t* rows,const unsigned char* records,int n) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.begun || p.nhot || !p.cache.sets || n<0 || n>p.cap || (n && (!rows || !records)))
      throw std::runtime_error("preload requires an idle non-fixed cached pipeline");
    for(int i=0;i<n;++i) {
      bool found=false;
      for(const auto& t:p.directory) found|=rows[i]>=t.row_start && rows[i]-t.row_start<t.row_count;
      if(!found) throw std::runtime_error("preload row outside table directory");
    }
    if(!n) return;
    check(cudaMemcpy(p.rows.p,rows,size_t(n)*8,cudaMemcpyHostToDevice));
    check(cudaMemcpy(p.records.p,records,size_t(n)*p.record_bytes,cudaMemcpyHostToDevice));
    check(cudaMemset(p.error.p,0,4)); check(cudaMemset(p.active_count.p,0,4));
    commit_keys<<<(n+255)/256,256>>>(p.rows.p,p.commit_keys.p,p.commit_order.p,n,p.cache.sets);
    check(cub::DeviceRadixSort::SortPairs(p.temp->p,p.temp_bytes,p.commit_keys.p,p.sorted_commit_keys.p,p.commit_order.p,p.sorted_commit_order.p,n));
    policy_ranges<<<(n+255)/256,256>>>(p.sorted_commit_keys.p,n,p.begins.p,p.finishes.p,p.active.p,p.active_count.p);
    policy_commit<<<std::min(n,p.cache.sets),32>>>(p.cache.view(),p.rows.p,p.records.p,p.sorted_commit_order.p,p.begins.p,p.finishes.p,p.error.p,p.active.p,p.active_count.p);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    int error; check(cudaMemcpy(&error,p.error.p,4,cudaMemcpyDeviceToHost));
    if(error) throw std::runtime_error("cache preload policy error");
  });
}
namespace {
__global__ void v3_resident(PolicyView cache,U64* count) {
  size_t size=size_t(cache.sets)*cache.ways; U64 local=0;
  for(size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<size;i+=size_t(gridDim.x)*256) local+=cache.tags[i]>=0;
  for(int d=16;d;d>>=1) local+=__shfl_down_sync(0xffffffff,local,d);
  if(threadIdx.x%32==0) atomicAdd(count,local);
}
}
extern "C" int eg_v3_preload_resident(void* h,uint64_t* count) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.begun || !count) throw std::runtime_error("preload observation is startup-only");
    check(cudaMemset(p.lbas.p,0,8));
    if(p.cache.sets) v3_resident<<<std::min(size_t(4096),(size_t(p.cache.sets)*p.cache.ways+255)/256),256>>>(p.cache.view(),p.lbas.p);
    check(cudaGetLastError()); check(cudaMemcpy(count,p.lbas.p,8,cudaMemcpyDeviceToHost));
  });
}
// Explicit diagnostic barrier, never used in the normal serving hot path.
namespace {
__device__ U64 v3_mix(U64 x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
__global__ void v3_fingerprint(PolicyView c,U64* out) {
  size_t n=size_t(c.sets)*c.ways;
  U64 resident=0,mx=0,ms=0,px=0,ps=0;
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    U64 h=v3_mix(i)^v3_mix(U64(c.tags[i]))^v3_mix(U64(c.ghost[i])+17)
      ^v3_mix(c.ages[i]+31)^v3_mix(U64(c.frequency[i])+47)^v3_mix(U64(c.segment[i])+61);
    mx^=h;ms+=h;
    if(c.tags[i]>=0) {
      ++resident; U64 d=v3_mix(i);
      for(int k=0;k<c.record_bytes/8;++k) d=v3_mix(d^reinterpret_cast<const U64*>(c.data+i*c.record_bytes)[k]);
      px^=d;ps+=d;
    }
  }
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<c.sets;i+=gridDim.x*blockDim.x) {
    U64 h=v3_mix(U64(i)+73)^v3_mix(c.epochs[i])^v3_mix(U64(c.hands[i])+89)^v3_mix(U64(c.ghost_count[i])+103);
    mx^=h;ms+=h;
  }
  for(int d=16;d;d>>=1) {
    resident+=__shfl_down_sync(0xffffffff,resident,d);
    mx^=__shfl_down_sync(0xffffffff,mx,d);ms+=__shfl_down_sync(0xffffffff,ms,d);
    px^=__shfl_down_sync(0xffffffff,px,d);ps+=__shfl_down_sync(0xffffffff,ps,d);
  }
  if(threadIdx.x%32==0) {
    atomicAdd(out,resident);atomicXor(out+1,mx);atomicAdd(out+2,ms);
    atomicXor(out+3,px);atomicAdd(out+4,ps);
  }
}
}
extern "C" int eg_v3_cache_fingerprint(void* h,uint64_t* out) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!out) throw std::runtime_error("null cache fingerprint output");
    check(cudaDeviceSynchronize()); Buffer<U64> digest(5);check(cudaMemset(digest.p,0,40));
    if(p.cache.sets) v3_fingerprint<<<256,256>>>(p.cache.view(),digest.p);
    check(cudaGetLastError());check(cudaMemcpy(out,digest.p,40,cudaMemcpyDeviceToHost));
  });
}

namespace {
// Immutable-row staging, independent of policy cache. The caller orders this
// after IO completion and before the next begin on the same preparation stream.
__global__ void v3_stage_publish(EgV2View v,int64_t* rows,unsigned char* records,
                                  int* count,int record_bytes) {
  if(threadIdx.x || blockIdx.x) return;
  *count=0;
  if(*v.error) return;
  for(int i=0;i<*v.unique_count;++i) {
    if(v.mode_bits[i]!=2) { atomicExch(v.error,103);return; }
  }
  // Single-thread metadata validation; payload copy is a separate kernel.
  *count=*v.unique_count;
}
__global__ void v3_stage_copy(EgV2View v,int64_t* rows,unsigned char* records,
                               const int* count,int record_bytes) {
  int u=blockIdx.x, lane=threadIdx.x;
  if(u>=*count) return;
  if(!lane) rows[u]=v.unique_rows[u];
  for(int i=lane;i<record_bytes;i+=blockDim.x)
    records[size_t(u)*record_bytes+i]=v.records[size_t(u)*record_bytes+i];
}
}
namespace {
__global__ void v3_draft_profile_tag(U64* state,U64* records,int capacity) {
  U64 slot=state[1];if(slot>=U64(capacity))return;
  records[slot*kProfileWidth+24]=0;
  records[slot*kProfileWidth+25]=4; // Explicit operation, not target Graph dispatch.
}
}
extern "C" int eg_v3_draft_profile_begin(void* h,void* stream) {
  int rc=guarded([&] { auto& p=v2_pipeline(h);
    if(!p.draft_count || p.draft_profile_active) throw std::runtime_error("invalid draft profile lifecycle");
    p.draft_profile_active=true;
    if(p.profile_capacity) { p.profile.swap(p.draft_profile);p.profile_state.swap(p.draft_profile_state); }
  });if(rc)return rc;
  rc=eg_v2_profile_begin(h,stream);if(rc)return rc;
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.profile_capacity) v3_draft_profile_tag<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(p.profile_state->p,p.profile->p,p.profile_capacity);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v3_draft_profile_end(void* h) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.draft_profile_active) throw std::runtime_error("draft profile was not begun");
    if(p.profile_capacity) { p.profile.swap(p.draft_profile);p.profile_state.swap(p.draft_profile_state); }
    p.draft_profile_active=false;
  });
}
extern "C" int eg_v3_draft_profile_view(void* h,uint64_t** records,uint64_t** state,int* capacity) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!records || !state || !capacity || p.draft_profile_active) throw std::runtime_error("invalid draft profile observation");
    *capacity=p.draft_profile?p.profile_capacity:0;
    *records=p.draft_profile?reinterpret_cast<uint64_t*>(p.draft_profile->p):nullptr;
    *state=p.draft_profile_state?reinterpret_cast<uint64_t*>(p.draft_profile_state->p):nullptr;
  });
}
namespace {
__global__ void v3_io_totals(EgV2View v,const int* input,U64* totals,bool owned_only=false, U64* zones=nullptr, U64 tail_lba=0) {
  const int tid=threadIdx.x, step=blockDim.x;
  if (!tid) {
    totals[1]+=*v.unique_count; totals[2]+=*v.read_count;
    totals[8]|=*v.error;
  }
  U64 references=0;
  if(owned_only) {
    const int n=min(*input,v.capacity);
    for(int i=tid;i<n;i+=step) references+=v.inverse[i]>=0;
  } else if(!tid) references=*input;
  for(int delta=16;delta;delta/=2) references+=__shfl_down_sync(0xffffffff,references,delta);
  if(!(tid%32) && references) atomicAdd(totals,references);
  if(zones) {
    U64 front=0;
    for(int i=tid;i<*v.read_count;i+=step) front+=v.lbas[i]<tail_lba;
    for(int delta=16;delta;delta/=2) front+=__shfl_down_sync(0xffffffff,front,delta);
    if(!(tid%32) && front) atomicAdd(zones,front);
  }
  U64 local[5]={};
  for(int i=tid;i<*v.read_count;i+=step) local[0]+=U64(v.sector_counts[i])*512;
  for(int i=tid;i<*v.unique_count;i+=step) {
    int src=v.sources[i]; if(src>=0 && src<4) local[1+src]++;
  }
  for(int j=0;j<5;j++) {
    U64 n=local[j];
    for(int offset=16;offset;offset/=2) n+=__shfl_down_sync(0xffffffff,n,offset);
    if(!(tid%32) && n) atomicAdd(totals+3+j,n);
  }
}
}
extern "C" int eg_v3_io_totals(void* h,uint64_t* totals,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || !totals)throw std::runtime_error("IO totals require active pipeline and 9 counters");
    v3_io_totals<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),p.input_count.p,reinterpret_cast<U64*>(totals));
    check(cudaGetLastError());
  });
}
extern "C" int eg_ch6_io_totals(void* h,uint64_t* totals,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || !totals)throw std::runtime_error("IO totals require active pipeline and 9 counters");
    v3_io_totals<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),p.input_count.p,reinterpret_cast<U64*>(totals),true);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v3_zone_totals(void* h,uint64_t* totals,uint64_t* front,uint64_t tail_lba,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || !totals || !front) throw std::runtime_error("invalid zone counter buffers");
    v3_io_totals<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),p.input_count.p,
      reinterpret_cast<U64*>(totals),true,reinterpret_cast<U64*>(front),tail_lba);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v3_draft_stage_enable(void* h) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.begun || p.draft_count) throw std::runtime_error("draft stage must be allocated once before use/capture");
    p.draft_rows=std::make_unique<Buffer<int64_t>>(p.cap);
    p.draft_records=std::make_unique<Buffer<unsigned char>>(size_t(p.cap)*p.record_bytes);
    p.draft_count=std::make_unique<Buffer<int>>(1);
    p.draft_totals=std::make_unique<Buffer<U64>>(10);
    check(cudaMemset(p.draft_totals->p,0,80));
    check(cudaMemset(p.draft_count->p,0,4));
    if(p.profile_capacity) {
      p.draft_profile=std::make_unique<Buffer<U64>>(size_t(p.profile_capacity)*kProfileWidth);
      p.draft_profile_state=std::make_unique<Buffer<U64>>(2);
      check(cudaMemset(p.draft_profile->p,0,size_t(p.profile_capacity)*kProfileWidth*8));
      check(cudaMemset(p.draft_profile_state->p,0,16));
    }
  });
}
extern "C" int eg_v3_draft_stage_publish(void* h,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || !p.draft_count) throw std::runtime_error("draft staging is not initialized");
    auto s=static_cast<cudaStream_t>(stream);
    v3_io_totals<<<1,128,0,s>>>(p.view(),p.input_count.p,p.draft_totals->p);
    v3_stage_publish<<<1,1,0,s>>>(p.view(),p.draft_rows->p,p.draft_records->p,p.draft_count->p,p.record_bytes);
    v3_stage_copy<<<p.bound,128,0,s>>>(p.view(),p.draft_rows->p,p.draft_records->p,p.draft_count->p,p.record_bytes);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v3_draft_stats(void* h,uint64_t* output) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.draft_totals || !output)throw std::runtime_error("draft stats unavailable");
    check(cudaMemcpy(output,p.draft_totals->p,80,cudaMemcpyDeviceToHost));
  });
}
extern "C" int eg_v3_draft_stage_clear(void* h,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.draft_count) throw std::runtime_error("draft staging is not initialized");
    check(cudaMemsetAsync(p.draft_count->p,0,4,static_cast<cudaStream_t>(stream)));
  });
}

extern "C" int eg_v3_reset_startup(void* h) {
  return guarded([&] { auto& p=v2_pipeline(h);
    // Explicit startup boundary only: captured addresses and IO queue state
    // survive. No serving call invokes this global observation barrier.
    check(cudaDeviceSynchronize()); p.cache.reset();
    if(p.draft_count) { check(cudaMemset(p.draft_count->p,0,4));check(cudaMemset(p.draft_totals->p,0,80)); }
    check(cudaMemset(p.error.p,0,4));
    if(p.profile_capacity) {
      check(cudaMemset(p.profile->p,0,size_t(p.profile_capacity)*kProfileWidth*8));
      check(cudaMemset(p.profile_state->p,0,16));
    }
    check(cudaDeviceSynchronize()); p.begun=false;
  });
}
extern "C" int eg_v2_begin(void* h,const int64_t* rows,const int* count,
 const int* modes,int mode,int bound,void* stream,EgV2View* out) {
  return guarded([&] {
    auto& p=v2_pipeline(h); if(!rows || !count || !out || mode<0 || mode>2 || bound<1 || bound>p.cap)
      throw std::runtime_error("invalid V2 device input");
    p.bound=bound;
    auto s=static_cast<cudaStream_t>(stream); auto v=p.view(); int grid=(bound+255)/256;
    check(cudaMemsetAsync(p.error.p,0,4,s));
    check(cudaMemsetAsync(p.bits.p,0,size_t(bound)*4,s));
    check(cudaMemsetAsync(p.lbas.p,255,size_t(bound)*8,s));
    check(cudaMemsetAsync(p.ends.p,0,size_t(bound)*8,s));
    v2_inputs<<<grid,256,0,s>>>(rows,count,modes,mode,bound,p.tables.p,p.ntables,
        p.rows.p,p.positions.p,p.modes.p,p.input_count.p,p.error.p);
    if(bound<=32 && p.small_sort) v2_small_unique<<<1,32,0,s>>>(p.rows.p,p.modes.p,v,p.positions.p);
    else {
    check(cub::DeviceRadixSort::SortPairs(p.temp->p,p.temp_bytes,p.rows.p,p.sorted.p,
        p.positions.p,p.sorted_positions.p,bound,0,64,s));
    sector_flags<<<grid,256,0,s>>>(p.sorted.p,p.flags.p,bound);
    check(cub::DeviceScan::InclusiveSum(p.temp->p,p.temp_bytes,p.flags.p,p.scan.p,bound,s));
    v2_unique<<<grid,256,0,s>>>(p.sorted.p,p.sorted_positions.p,p.flags.p,p.scan.p,
        p.modes.p,bound,v,p.positions.p);
    }
    profile_mark(p,12,s);
    v2_lookup<<<(bound+3)/4,128,0,s>>>(v,p.cache.view(),p.hot.p,p.hot_data.p,p.nhot,
        p.tables.p,p.ntables,p.group_keys.p,p.commit_order.p,
        p.hot_hash?p.hot_hash->p:nullptr,p.hot_hash_size,
        p.draft_rows?p.draft_rows->p:nullptr,p.draft_records?p.draft_records->p:nullptr,
        p.draft_count?p.draft_count->p:nullptr,
        p.draft_totals && !p.draft_profile_active?p.draft_totals->p+9:nullptr);
    profile_mark(p,30,s);
    if(p.compact.meta) v2_compact_keys<<<grid,256,0,s>>>(v,p.compact,p.record_bytes,
        p.group_keys.p,p.payload_offsets.p,p.scale_offsets.p);
    profile_mark(p,13,s);
    if(bound<=32 && p.small_sort) v2_small_groups<<<1,32,0,s>>>(p.group_keys.p,v,p.sorted_groups.p,
        p.sorted_commit_order.p,p.groups.p,p.group_begin.p,p.group_end.p);
    else {
    check(cub::DeviceRadixSort::SortPairs(p.temp->p,p.temp_bytes,p.group_keys.p,p.sorted_groups.p,
        p.commit_order.p,p.sorted_commit_order.p,bound,0,64,s));
    sector_flags<<<grid,256,0,s>>>(p.sorted_groups.p,p.flags.p,bound);
    check(cub::DeviceScan::InclusiveSum(p.temp->p,p.temp_bytes,p.flags.p,p.scan.p,bound,s));
    sector_groups<<<grid,256,0,s>>>(p.sorted_groups.p,p.flags.p,p.scan.p,bound,
        p.error.p,p.groups.p,p.read_count.p);
    v2_group_ranges<<<grid,256,0,s>>>(p.sorted_groups.p,p.scan.p,bound,p.group_begin.p,p.group_end.p);
    }
    if(p.compact.meta) {
      v2_compact_intervals<<<grid,256,0,s>>>(v,p.directory[0],p.compact.groups,p.record_bytes,p.compact.unit_sectors,
          p.group_keys.p,p.groups.p,p.row_read.p);
    } else {
    v2_intervals<<<grid,256,0,s>>>(v,p.tables.p,p.ntables,p.groups.p,p.ends.p,
        p.row_read.p,p.payload_offsets.p,p.scale_offsets.p,p.record_bytes);
    sector_counts<<<grid,256,0,s>>>(p.lbas.p,p.ends.p,p.counts.p,p.read_count.p,bound,p.error.p);
    v2_adjust<<<grid,256,0,s>>>(v,p.tables.p,p.ntables,p.row_read.p,p.payload_offsets.p,p.scale_offsets.p,p.record_bytes);
    }
    check(cudaGetLastError());
    profile_mark(p,1,s);
    if(p.profile_capacity) v2_profile_counts<<<1,256,0,s>>>(p.profile_state->p,
        p.profile->p,p.profile_capacity,v,p.input_count.p);
    check(cudaGetLastError()); *out=v; p.begun=true;
  });
}
extern "C" int eg_v2_stream_view(void* h,uint64_t layer,EgV2StreamView* out) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || p.format!=0 || !out) throw std::runtime_error("streaming requires a begun DeepSeek planner");
    *out={p.view(),p.group_begin.p,p.group_end.p,p.sorted_commit_order.p,
          p.payload_offsets.p,p.scale_offsets.p,reinterpret_cast<const uint64_t*>(p.profile_dispatch),layer};
  });
}
extern "C" int eg_v3_stream_view(void* h,uint64_t layer,EgV2StreamView* out,int* width) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || !out || !width) throw std::runtime_error("streaming requires a begun planner");
    *out={p.view(),p.group_begin.p,p.group_end.p,p.sorted_commit_order.p,
          p.payload_offsets.p,p.scale_offsets.p,reinterpret_cast<const uint64_t*>(p.profile_dispatch),layer};
    *width=p.record_bytes;
  });
}
extern "C" int eg_v2_extract_wave(void* h,int begin,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || begin<0 || begin>=p.bound || begin%p.wave)
      throw std::runtime_error("invalid V2 wave");
    v2_extract<<<p.wave,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),
        p.group_begin.p,p.group_end.p,p.sorted_commit_order.p,p.payload_offsets.p,p.scale_offsets.p,begin,p.record_bytes);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v2_mock_wave(void* h,int begin,const unsigned char* image,
 uint64_t bytes,uint64_t first,int disk,int fail,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || begin<0 || begin>=p.bound || begin%p.wave || !image || bytes%512 || disk<0)
      throw std::runtime_error("invalid V2 mock IO");
    v2_mock<<<p.wave,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),begin,image,bytes,first,disk,fail);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v2_commit(void* h,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h); if(!p.begun) throw std::runtime_error("V2 not begun");
    if(!p.cache.sets) return;
    auto s=static_cast<cudaStream_t>(stream); int grid=(p.bound+255)/256;
    profile_mark(p,5,s);
    check(cudaMemsetAsync(p.active_count.p,0,4,s));
    v2_commit_keys<<<grid,256,0,s>>>(p.view(),p.positions.p,p.cache.sets,p.commit_keys.p,p.commit_order.p);
    if(p.bound<=32 && p.small_sort) v2_small_commits<<<1,32,0,s>>>(p.commit_keys.p,p.bound,
        p.sorted_commit_order.p,p.begins.p,p.finishes.p,p.active.p,p.active_count.p);
    else {
    check(cub::DeviceRadixSort::SortPairs(p.temp->p,p.temp_bytes,p.commit_keys.p,p.sorted_commit_keys.p,
        p.commit_order.p,p.sorted_commit_order.p,p.bound,0,64,s));
    v2_ranges<<<grid,256,0,s>>>(p.sorted_commit_keys.p,p.bound,p.begins.p,p.finishes.p,p.active.p,p.active_count.p);
    }
    if(p.cache.algorithm==0 && p.warp_lru) {
      if(p.cache.ways<=32) v2_launch_lru<1>(p,s);
      else if(p.cache.ways<=64) v2_launch_lru<2>(p,s);
      else if(p.cache.ways<=128) v2_launch_lru<4>(p,s);
      else v2_launch_lru<8>(p,s);
    }
    else policy_commit<<<std::min(p.bound,p.cache.sets),32,0,s>>>(p.cache.view(),p.unique.p,p.records.p,
          p.sorted_commit_order.p,p.begins.p,p.finishes.p,p.error.p,p.active.p,p.active_count.p);
    check(cudaGetLastError());
    profile_mark(p,6,s);
  });
}
extern "C" int eg_ch6_external_scales(void* h,const unsigned char* scales,int64_t first,int64_t end) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.format!=4 || !scales || first<0 || end<=first) throw std::runtime_error("invalid GPU scale shard");
    p.row_scales=scales; p.scale_first=first; p.scale_end=end;
  });
}
extern "C" int eg_v2_publish(void* h,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun) throw std::runtime_error("V2 not begun");
    v2_output<<<(p.bound+3)/4,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),
        p.input_count.p,p.output.p,p.bound,p.format,p.dimensions,p.record_bytes,p.global_scale,p.row_scales,p.scale_first,p.scale_end);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v2_publish_to(void* h,uint16_t* output,int n,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || n<0 || n>p.cap || (n && !output)) throw std::runtime_error("invalid direct V2 output");
    if(n) v2_output<<<(n+3)/4,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),
        p.input_count.p,output,n,p.format,p.dimensions,p.record_bytes,p.global_scale,p.row_scales,p.scale_first,p.scale_end);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v3_publish_raw(void* h,unsigned char* output,int n,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(!p.begun || p.format==0 || n<0 || n>p.bound || (n && !output))
      throw std::runtime_error("invalid raw Qwen output");
    if(n) v3_raw<<<(n+3)/4,128,0,static_cast<cudaStream_t>(stream)>>>(p.view(),p.input_count.p,output,n,p.record_bytes);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v3_mask_rows(void* h,int64_t* rows,int n,int64_t first,int64_t end,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.format==0 || !rows || n<0 || n>p.cap || first<0 || end<first)
      throw std::runtime_error("invalid Qwen ownership range");
    if(n) v3_mask<<<(n+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(rows,n,first,end);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v2_finish(void* h,void* stream) {
  int rc=eg_v2_publish(h,stream);
  return rc?rc:eg_v2_commit(h,stream);
}
extern "C" int eg_v2_copy_output(void* h,uint16_t* out,int n,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h); if(!p.begun || n<0 || n>p.cap || (n && !out))
      throw std::runtime_error("invalid V2 output");
    if(n) v2_copy<<<(n*(p.dimensions/4)+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(p.view(),p.input_count.p,out,n,p.dimensions/4);
    check(cudaGetLastError());
  });
}
extern "C" int eg_v2_matrix_input_policy(void* h,const void* indices,int bits,int tokens,
 int heads,int local,int head_start,int64_t rs,int64_t cs,const int* phases,
 int active_tokens,int decode_tokens,int decode_mode,int prefill_mode,void* stream,void** rows,void** count,void** modes) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if((bits!=32 && bits!=64) || tokens<0 || heads<1 || local<1 || head_start<0 ||
       int64_t(tokens)*local>p.cap || rs<0 || cs<0 || decode_mode<0 || decode_mode>2 || prefill_mode<0 || prefill_mode>2 ||
       active_tokens<0 || active_tokens>tokens || decode_tokens<0 || decode_tokens>active_tokens ||
       (tokens && !indices) || !rows || !count || !modes)
      throw std::runtime_error("invalid V2 matrix input");
    if(p.profile_capacity) v2_profile_phases<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
        p.profile_state->p,p.profile->p,p.profile_capacity,phases,active_tokens,decode_tokens);
    v2_matrix<<<std::max(1,(tokens*local+255)/256),256,0,static_cast<cudaStream_t>(stream)>>>(
        indices,bits,tokens,heads,local,head_start,rs,cs,p.tables.p,p.ntables,phases,active_tokens,decode_tokens,decode_mode,prefill_mode,
        p.group_keys.p,p.input_modes.p,p.input_size.p);
    check(cudaGetLastError()); *rows=p.group_keys.p; *count=p.input_size.p; *modes=p.input_modes.p;
  });
}
extern "C" int eg_v2_matrix_input(void* h,const void* indices,int bits,int tokens,
 int heads,int local,int head_start,int64_t rs,int64_t cs,const int* phases,
 int active_tokens,int decode_tokens,int decode_mode,void* stream,void** rows,void** count,void** modes) {
  return eg_v2_matrix_input_policy(h,indices,bits,tokens,heads,local,head_start,rs,cs,phases,
      active_tokens,decode_tokens,decode_mode,2,stream,rows,count,modes);
}
extern "C" int eg_v2_cache_view(void* h,void** pointers,uint64_t* sizes) {
  return guarded([&] { auto& p=v2_pipeline(h); if(!pointers || !sizes) throw std::runtime_error("null view");
    auto v=p.cache.view(); size_t n=size_t(v.sets)*v.ways;
    void* ptrs[]={v.tags,v.ghost,v.ages,v.epochs,v.frequency,v.segment,v.data,v.hands,v.ghost_count};
    size_t lengths[]={n*8,n*8,n*8,size_t(v.sets)*8,n,n,n*size_t(p.record_bytes),size_t(v.sets)*4,size_t(v.sets)*4};
    for(int i=0;i<9;++i) { pointers[i]=ptrs[i]; sizes[i]=lengths[i]; }
  });
}
extern "C" int eg_v2_memory(void* h,uint64_t* bytes) {
  return guarded([&] { auto& p=v2_pipeline(h); if(!bytes) throw std::runtime_error("null budget");
    bytes[0]=p.cache.bytes(); bytes[1]=uint64_t(p.nhot)*(p.record_bytes+8)+uint64_t(p.hot_hash_size)*4;
    bytes[2]=p.borrowed_staging?0:uint64_t(p.wave)*8192;
    auto size=[](const auto& b) { return uint64_t(b.count)*sizeof(*b.p); };
    bytes[3]=size(p.tables)+size(p.rows)+size(p.sorted)+size(p.unique)+size(p.group_keys)+
        size(p.sorted_groups)+size(p.groups)+size(p.positions)+size(p.sorted_positions)+
        size(p.flags)+size(p.scan)+size(p.inverse)+size(p.bits)+size(p.sources)+
        size(p.input_count)+size(p.unique_count)+size(p.read_count)+size(p.error)+
        size(p.counts)+size(p.disks)+size(p.row_read)+size(p.payload_offsets)+
        size(p.scale_offsets)+size(p.modes)+size(p.input_modes)+size(p.input_size)+
        size(p.group_begin)+size(p.group_end)+size(p.token_phases)+size(p.lbas)+size(p.ends)+
        size(p.commit_keys)+size(p.sorted_commit_keys)+size(p.commit_order)+
        size(p.sorted_commit_order)+size(p.begins)+size(p.finishes)+size(p.active)+
        size(p.active_count)+size(p.records)+size(p.output)+p.temp_bytes+
        (p.profile?size(*p.profile):0)+(p.profile_state?size(*p.profile_state):0);
    if(p.draft_count) bytes[3]+=size(*p.draft_rows)+size(*p.draft_records)+size(*p.draft_count)+size(*p.draft_totals);
    if(p.draft_profile) bytes[3]+=size(*p.draft_profile)+size(*p.draft_profile_state);
    bytes[4]=bytes[0]+bytes[1]+bytes[2]+bytes[3];
  });
}
extern "C" int eg_v2_hot_index(void* h,int hashed) {
  return guarded([&] {
    auto& p=v2_pipeline(h);
    if(p.begun) throw std::runtime_error("hot index is initialization-only");
    if(!hashed || !p.nhot) { p.hot_hash.reset(); p.hot_hash_size=0; return; }
    if(p.nhot>(1<<29)) throw std::runtime_error("hot hash index exceeds bounded capacity");
    int size=2; while(size<2*p.nhot) size*=2;
    auto slots=std::make_unique<Buffer<int>>(size);
    check(cudaMemset(slots->p,0,size_t(size)*4));
    v2_hot_hash_build<<<(p.nhot+255)/256,256>>>(p.hot.p,p.nhot,slots->p,size);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    p.hot_hash=std::move(slots); p.hot_hash_size=size;
  });
}
extern "C" int eg_v2_share_staging(void* h,void* owner) {
  return guarded([&] {
    auto& p=v2_pipeline(h); auto& other=v2_pipeline(owner);
    if(&p==&other || p.begun || p.device!=other.device || p.wave>other.wave || other.borrowed_staging)
      throw std::runtime_error("invalid staging owner/wave/lifecycle");
    check(cudaFree(p.staging.p)); p.staging.p=nullptr; p.staging.count=0;
    p.borrowed_staging=other.staging.p;
  });
}
extern "C" int eg_v2_close(void* h) {
  return guarded([&] { if(h) { auto& p=v2_pipeline(h); delete &p; } });
}
extern "C" int eg_v2_kernel_options(void* h,int lru,int small) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(p.begun || (lru!=0 && lru!=1) || (small!=0 && small!=1))
      throw std::runtime_error("kernel options are immutable after the first submission");
    p.warp_lru=lru; p.small_sort=small;
  });
}
namespace {
__global__ void v2_assert_status(const int* error) { if(*error) __trap(); }
__global__ void v2_phases(const unsigned char* prefilling,const int* requests,
                          const unsigned char* valid,int nr,int nt,int* phases) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=nt) return;
  int r=requests[i];
  phases[i]=(r<0 || r>=nr || (valid && !valid[i])) ? -1 : prefilling[r]?0:1;
}
}
extern "C" int eg_v2_request_phases(void* h,const unsigned char* prefilling,
 const int* requests,const unsigned char* valid,int nr,int nt,void* stream,void** out) {
  return guarded([&] { auto& p=v2_pipeline(h);
    if(nr<1 || nt<0 || nt>p.cap || !prefilling || !requests || !out)
      throw std::runtime_error("invalid request phase metadata");
    if(nt) v2_phases<<<(nt+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(prefilling,
        requests,valid,nr,nt,p.token_phases.p);
    check(cudaGetLastError()); *out=p.token_phases.p;
  });
}
extern "C" int eg_v2_assert_success(void* h,void* stream) {
  return guarded([&] { auto& p=v2_pipeline(h);
    v2_assert_status<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(p.error.p);
    check(cudaGetLastError());
  });
}
