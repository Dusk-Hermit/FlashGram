#pragma once
#include <stdint.h>

// Experimental component ABI, not a serving-engine ABI. One in-flight operation
// per handle; same CUDA device/context for all pointers and streams. Host wrappers
// synchronize solely to copy results into the Python test harness.
extern "C" {
struct EgPlanView {
  int64_t *unique_rows, *blocks;
  int *inverse, *first_positions, *hot_slots, *offsets, *count, *error;
};
const char* eg_last_error();
void* eg_create(int device, int capacity, int64_t row_start, int64_t row_count,
                const int64_t* hot_rows, int hot_count, int cache_sets);
int eg_destroy(void* handle);
int eg_plan_host(void* handle, const int64_t* rows, int n, int64_t* unique,
                 int* inverse, int* first, int* hot, int64_t* blocks,
                 int* offsets, int* count);
// No D2H or host wait here. Output view contains DEVICE pointers owned by handle.
// Consumer must honor stream dependency AND error==0 before using addresses.
int eg_plan_device(void* handle, const int64_t* rows, int n, void* cuda_stream,
                   EgPlanView* view);
int eg_dequant_host(void* handle, const unsigned char* records, int unique_count,
                    const int* inverse, int n, uint16_t* output);
int eg_dequant_blocks_host(void* handle, const unsigned char* blocks, int block_count,
                           const int* block_indices, const int* row_offsets,
                           int n, uint16_t* output);
int eg_cache_query_host(void* handle, const int64_t* rows, int n,
                        int* hits, unsigned char* output);
int eg_cache_commit_host(void* handle, const int64_t* rows,
                         const unsigned char* records, int n);
// Serialized host-planned GPU pipeline; host descriptors are retained internally.
// Only begin's hit metadata and test-only observe return device data to host.
void* eg_pipeline_open(int device, int capacity, int64_t start, int64_t rows,
                       const int64_t* hot, const unsigned char* hot_data,
                       int hot_count, int cache_sets);
int eg_pipeline_begin(void* handle, const int64_t* unique, int unique_count,
                      const int* hot_slots, const int* inverse, int references,
                      int* host_hits);
int eg_pipeline_stream(void* handle, void** stream);
int eg_pipeline_stage(void* handle, const unsigned char* device_blocks,
                      int count, int stride, const int* destinations,
                      const int* block_indices, const int* offsets, int n);
int eg_pipeline_finish(void* handle, const int* update_order, int cold_count,
                       void** device_output);
int eg_pipeline_wait(void* handle, void* consumer_stream);
int eg_pipeline_release(void* handle, void* consumer_stream);
int eg_pipeline_retired(void* handle, int* retired);
int eg_pipeline_abort(void* handle);
int eg_pipeline_observe(void* handle, uint16_t* host_output);
int eg_pipeline_close(void* handle);
int eg_pipeline_configure_policy(void* handle, int ways, int algorithm);
int eg_pipeline_configure_outputs(void* handle, int slots);
int eg_pipeline_available(void* handle, int* count);
int eg_pipeline_use_io_stream(void* handle, void* stream);
int eg_pipeline_wait_ticket(void* handle, unsigned long long generation, void* stream);
int eg_pipeline_release_ticket(void* handle, unsigned long long generation, void* stream);
int eg_pipeline_retired_ticket(void* handle, unsigned long long generation, int* retired);
int eg_pipeline_observe_ticket(void* handle, unsigned long long generation, uint16_t* output);
int eg_pipeline_copy_into(void* handle, unsigned long long generation, uint16_t* output,
                          const int* positions, int n, int total, void* stream);
int eg_pipeline_memory(void* handle, uint64_t* bytes); // six entries, total is [5]
void* eg_policy_open(int device, int capacity, int sets, int ways, int algorithm);
int eg_policy_query(void* handle, const int64_t* rows, int n, int* hits, unsigned char* records, float* ms);
int eg_policy_commit(void* handle, const int64_t* rows, const unsigned char* records, int n, float* ms);
int eg_policy_device_commit(void* handle, const int64_t* rows, const unsigned char* records, int n, void* stream);
int eg_policy_device_query(void* handle, const int64_t* rows, int n, int* hits, unsigned char* records, void* stream);
int eg_policy_status_pointer(void* handle, void** error);
int eg_policy_memory(void* handle, uint64_t* bytes); // three entries, total is [2]
int eg_policy_seed_fixture(void* handle, void* stream); // benchmark-only complete population
int eg_policy_close(void* handle);

// V2 center-scale stage: already classified device misses -> grouped variable
// sector reads -> records/BF16. NOT the V1 coordinator or a physical IO backend.
// One in-flight generation per handle, all work on caller stream. Device counts
// and errors never copied to host. Buffers/views remain owned by the handle.
struct EgSectorView {
  int64_t* groups;
  uint64_t* lbas;
  int *sector_counts, *read_count, *error;
  unsigned char *staging, *records;
  uint16_t* bf16;
  int capacity, staging_stride;
};
void* eg_sector_open(int device, int capacity, int64_t row_start, int64_t row_count,
                     int group_sectors, uint64_t table_lba);
int eg_sector_plan(void* handle, const int64_t* device_rows,
                    const int* device_count, void* stream, EgSectorView* view);
// Caller establishes successful IO completion and DMA visibility on stream.
// Nonzero device_io_error suppresses extraction; no host-side readiness test.
int eg_sector_extract(void* handle, const int* device_io_error, void* stream);
int eg_sector_close(void* handle);

struct EgV2Table {
  int64_t row_start, row_count, group_base;
  uint64_t base_lba, window_first, window_count;
  int sectors, disk;
};
struct EgV2View {
  int64_t *unique_rows;
  int *unique_count, *inverse, *mode_bits, *sources;
  uint64_t *lbas;
  int *sector_counts, *disks, *read_count, *error;
  unsigned char *staging, *records;
  uint16_t* output;
  int capacity, wave_size, staging_stride;
};
struct EgV2StreamView {
  EgV2View view;
  const int *group_begin,*group_end,*order,*payload_offsets,*scale_offsets;
  const uint64_t* dispatch;
  uint64_t layer;
};
int eg_v2_stream_view(void* handle, uint64_t layer, EgV2StreamView* out);
int eg_v3_stream_view(void* handle, uint64_t layer, EgV2StreamView* out, int* record_bytes);
void* eg_v2_open(int device, int capacity, const EgV2Table* tables, int table_count,
                 const int64_t* hot_rows, const unsigned char* hot_records, int hot_count,
                 int sets, int ways, int algorithm, int wave_size);
// Formats: 0=DeepSeek 264B, 1=Qwen E4M3 160B/global scale,
// 2=Qwen BF16 320B. Same IO view ABI; Qwen tables use sectors=1.
void* eg_v3_open(int device, int capacity, const EgV2Table* tables, int table_count,
                 const int64_t* hot_rows, const unsigned char* hot_records, int hot_count,
                 int sets, int ways, int algorithm, int wave_size, int format, float scale);
int eg_v3_publish_raw(void* handle, unsigned char* output, int references, void* stream);
int eg_v3_mask_rows(void* handle, int64_t* rows, int references,
                    int64_t first, int64_t end, void* stream);
int eg_v2_begin(void* handle, const int64_t* rows, const int* device_count,
                 const int* device_modes, int default_mode, int reference_bound,
                 void* stream, EgV2View* view);
// Wave payload is compacted into staging slots [0,wave_size). Consumer enqueues
// backend work first, then extract on same stream before reusing those slots.
int eg_v2_extract_wave(void* handle, int wave_begin, void* stream);
int eg_v2_mock_wave(void* handle, int wave_begin, const unsigned char* device_image,
                     uint64_t image_bytes, uint64_t image_first_lba, int disk,
                     int fail_read, void* stream);
int eg_v2_finish(void* handle, void* stream);
int eg_v2_publish(void* handle, void* stream);
int eg_v2_commit(void* handle, void* stream);
int eg_v2_copy_output(void* handle, uint16_t* output, int references, void* stream);
int eg_v2_matrix_input(void* handle, const void* indices, int bits, int tokens,
                        int heads, int local_heads, int head_start, int64_t row_stride,
                        int64_t column_stride, const int* phases, int active_tokens,
                        int decode_tokens, int decode_mode,
                        void* stream, void** rows, void** count, void** modes);
int eg_v2_matrix_input_policy(void* handle, const void* indices, int bits, int tokens,
                        int heads, int local_heads, int head_start, int64_t row_stride,
                        int64_t column_stride, const int* phases, int active_tokens,
                        int decode_tokens, int decode_mode, int prefill_mode,
                        void* stream, void** rows, void** count, void** modes);
// Test observation / budget inspection only, never used to advance serving.
int eg_v2_cache_view(void* handle, void** pointers, uint64_t* sizes);
int eg_v2_memory(void* handle, uint64_t* bytes);
int eg_v2_assert_success(void* handle, void* stream);
int eg_v2_kernel_options(void* handle, int warp_lru, int small_sort);
int eg_v2_request_phases(void* handle, const unsigned char* is_prefilling,
                          const int* token_to_request, const unsigned char* valid,
                          int requests, int tokens, void* stream, void** output);
int eg_v2_close(void* handle);
}
