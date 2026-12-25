// Linux-only, single-owner bounded READ_FIXED component. Raw access is V2 opt-in.
// Kernel-pinned host buffers are retained for the full ring lifetime. CUDA host
// registration/H2D scheduling belong to the later relay coordinator.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <linux/fs.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/ioctl.h>
#include <sys/file.h>
#include <unistd.h>

enum { BLOCK_BYTES = 1024, BUFFER_STRIDE = 4096, MAX_CAPACITY = 2048 };
struct eg_uring {
  int ring_fd, file_fd, single_map, registered, poisoned;
  unsigned capacity, pending, generation;
  uint64_t block_count, read_requests, read_bytes, batches, peak_inflight;
  uint64_t first_lba;
  unsigned stride, max_bytes, sector_mode;
  void *sq_map, *cq_map, *sqes_map;
  size_t sq_size, cq_size, sqes_size;
  unsigned *sq_head, *sq_tail, *sq_mask, *sq_array;
  unsigned *cq_head, *cq_tail, *cq_mask;
  struct io_uring_sqe *sqes;
  struct io_uring_cqe *cqes;
  unsigned char *buffers;
};

static unsigned acquire(unsigned *value) { return __atomic_load_n(value, __ATOMIC_ACQUIRE); }
static void release(unsigned *value, unsigned next) { __atomic_store_n(value, next, __ATOMIC_RELEASE); }

int eg_uring_close(void *handle) {
  struct eg_uring *r = handle;
  if (!r) return 0;
  // A fatal ring syscall is fail-stop. Do not free memory that might still be
  // referenced by outstanding IO. The isolated worker process must be retired.
  if (r->pending) return -EBUSY;
  if (r->registered) syscall(__NR_io_uring_register, r->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0);
  if (r->ring_fd >= 0) close(r->ring_fd);
  if (r->sqes_map != MAP_FAILED) munmap(r->sqes_map, r->sqes_size);
  if (r->cq_map != MAP_FAILED && !r->single_map) munmap(r->cq_map, r->cq_size);
  if (r->sq_map != MAP_FAILED) munmap(r->sq_map, r->sq_size);
  if (r->file_fd >= 0) close(r->file_fd);
  free(r->buffers);
  free(r);
  return 0;
}

static void *open_reader(const char *path, uint64_t block_count, unsigned capacity,
                        uint64_t first_lba, int sector_mode, int allow_raw, unsigned sector_buffer_bytes, int *error) {
  *error = 0;
  unsigned unit = sector_mode ? 512 : BLOCK_BYTES;
  if (!capacity || capacity > MAX_CAPACITY || block_count > INT64_MAX / unit ||
      first_lba > INT64_MAX / unit - block_count) {
    *error = EINVAL; return NULL;
  }
  struct eg_uring *r = calloc(1, sizeof(*r));
  if (!r) { *error = ENOMEM; return NULL; }
  r->ring_fd = r->file_fd = -1;
  r->sq_map = r->cq_map = r->sqes_map = MAP_FAILED;
  r->capacity = capacity; r->block_count = block_count;
  r->sector_mode = sector_mode; r->first_lba = first_lba;
  r->stride = sector_mode ? sector_buffer_bytes : BUFFER_STRIDE;
  r->max_bytes = sector_mode ? sector_buffer_bytes : BLOCK_BYTES;
  r->file_fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (r->file_fd < 0) goto fail;
  // Multiple TP readers may coexist. A project exporter takes LOCK_EX before
  // the first write; reject a live writer and retain this lock until close.
  // Advisory locks do not replace raw-target identity/mount/O_EXCL checks.
  if (sector_mode && flock(r->file_fd, LOCK_SH | LOCK_NB)) goto fail;
  struct stat st;
  if (fstat(r->file_fd, &st)) goto fail;
  uint64_t bytes = st.st_size;
  if (S_ISBLK(st.st_mode) && sector_mode && allow_raw) {
    unsigned logical = 0;
    if (ioctl(r->file_fd, BLKSSZGET, &logical) || logical != 512 ||
        ioctl(r->file_fd, BLKGETSIZE64, &bytes)) { errno = EINVAL; goto fail; }
  } else if (!S_ISREG(st.st_mode)) { errno = EINVAL; goto fail; }
  if (sector_mode ? bytes < (first_lba+block_count)*512 : bytes != block_count*BLOCK_BYTES) {
    errno = EINVAL; goto fail;
  }
  struct io_uring_params p = {0};
  r->ring_fd = syscall(__NR_io_uring_setup, capacity, &p);
  if (r->ring_fd < 0) goto fail;
  r->sq_size = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  r->cq_size = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  r->single_map = !!(p.features & IORING_FEAT_SINGLE_MMAP);
  if (r->single_map && r->cq_size > r->sq_size) r->sq_size = r->cq_size;
  r->sq_map = mmap(NULL, r->sq_size, PROT_READ | PROT_WRITE, MAP_SHARED, r->ring_fd, IORING_OFF_SQ_RING);
  if (r->sq_map == MAP_FAILED) goto fail;
  r->cq_map = r->single_map ? r->sq_map : mmap(NULL, r->cq_size, PROT_READ | PROT_WRITE, MAP_SHARED, r->ring_fd, IORING_OFF_CQ_RING);
  if (r->cq_map == MAP_FAILED) goto fail;
  r->sqes_size = p.sq_entries * sizeof(struct io_uring_sqe);
  r->sqes_map = mmap(NULL, r->sqes_size, PROT_READ | PROT_WRITE, MAP_SHARED, r->ring_fd, IORING_OFF_SQES);
  if (r->sqes_map == MAP_FAILED) goto fail;
  char *sq = r->sq_map, *cq = r->cq_map;
  r->sq_head = (unsigned *)(sq + p.sq_off.head);
  r->sq_tail = (unsigned *)(sq + p.sq_off.tail);
  r->sq_mask = (unsigned *)(sq + p.sq_off.ring_mask);
  r->sq_array = (unsigned *)(sq + p.sq_off.array);
  r->cq_head = (unsigned *)(cq + p.cq_off.head);
  r->cq_tail = (unsigned *)(cq + p.cq_off.tail);
  r->cq_mask = (unsigned *)(cq + p.cq_off.ring_mask);
  r->sqes = r->sqes_map; r->cqes = (struct io_uring_cqe *)(cq + p.cq_off.cqes);
  int allocation = posix_memalign((void **)&r->buffers, 4096, (size_t)capacity * r->stride);
  if (allocation) { errno = allocation; goto fail; }
  struct iovec vectors[MAX_CAPACITY];
  for (unsigned i = 0; i < capacity; ++i)
    vectors[i] = (struct iovec){r->buffers + (size_t)i * r->stride, r->max_bytes};
  if (syscall(__NR_io_uring_register, r->ring_fd, IORING_REGISTER_BUFFERS, vectors, capacity) < 0) goto fail;
  r->registered = 1;
  return r;
fail:
  *error = errno;
  eg_uring_close(r);
  return NULL;
}

void *eg_uring_open(const char *path, uint64_t blocks, unsigned cap, int *error) {
  return open_reader(path, blocks, cap, 0, 0, 0, 0, error);
}
void *eg_uring_open_v2(const char *path, uint64_t first, uint64_t sectors,
                       unsigned cap, int allow_raw, int *error) {
  return open_reader(path, sectors, cap, first, 1, allow_raw, 8192, error);
}

static int read_batch(void *handle, const uint64_t *blocks, const unsigned *counts,
                      unsigned n, unsigned char *output) {
  struct eg_uring *r = handle;
  if (!r || r->poisoned || r->pending) return -EBUSY;
  if (n > r->capacity) return -EINVAL;
  for (unsigned i = 0; i < n; ++i) {
    uint64_t base = r->sector_mode ? r->first_lba : 0;
    unsigned units = r->sector_mode ? (counts ? counts[i] : 0) : 1;
    if (!units || (r->sector_mode && units > 16) || blocks[i] < base ||
        blocks[i]-base >= r->block_count || units > r->block_count-(blocks[i]-base)) return -ERANGE;
    if (!r->sector_mode)
      for (unsigned j = 0; j < i; ++j) if (blocks[i] == blocks[j]) return -EINVAL;
  }
  if (!n) return 0;
  if (r->generation == UINT32_MAX) return -EOVERFLOW;
  ++r->generation;
  unsigned tail = acquire(r->sq_tail);
  for (unsigned i = 0; i < n; ++i) {
    unsigned slot = (tail + i) & *r->sq_mask;
    struct io_uring_sqe *entry = &r->sqes[slot];
    memset(entry, 0, sizeof(*entry));
    entry->opcode = IORING_OP_READ_FIXED;
    entry->fd = r->file_fd;
    entry->off = blocks[i] * (r->sector_mode ? 512 : BLOCK_BYTES);
    entry->addr = (uintptr_t)(r->buffers + (size_t)i * r->stride);
    entry->len = r->sector_mode ? counts[i]*512 : BLOCK_BYTES;
    entry->buf_index = i;
    entry->user_data = ((uint64_t)r->generation << 32) | i;
    r->sq_array[slot] = slot;
  }
  r->pending = n;
  release(r->sq_tail, tail + n);
  r->read_requests += n; ++r->batches;
  if (n > r->peak_inflight) r->peak_inflight = n;
  unsigned done = 0;
  int first_error = 0;
  unsigned char seen[MAX_CAPACITY] = {0};
  while (done < n) {
    unsigned head = acquire(r->cq_head), end = acquire(r->cq_tail);
    while (head != end) {
      struct io_uring_cqe entry = r->cqes[head & *r->cq_mask];
      unsigned index = (unsigned)entry.user_data;
      if ((entry.user_data >> 32) != r->generation || index >= n || seen[index]) {
        // Unexpected completions mean ownership cannot be established safely.
        r->poisoned = 1; release(r->cq_head, head + 1); return -EPROTO;
      }
      seen[index] = 1;
      unsigned expected = r->sector_mode ? counts[index]*512 : BLOCK_BYTES;
      if (entry.res != (int)expected && !first_error) first_error = entry.res < 0 ? entry.res : -EIO;
      if (entry.res > 0) r->read_bytes += (unsigned)entry.res;
      ++head; ++done; --r->pending;
    }
    release(r->cq_head, head);
    if (done == n) break;
    unsigned remaining_sq = acquire(r->sq_tail) - acquire(r->sq_head);
    int rc = syscall(__NR_io_uring_enter, r->ring_fd, remaining_sq, 1, IORING_ENTER_GETEVENTS, NULL, 0);
    if (rc < 0 && errno != EINTR) { r->poisoned = 1; return -errno; }
  }
  if (first_error) return first_error;  // Every CQE was drained before reuse.
  for (unsigned i = 0; output && i < n; ++i)
    memcpy(output + (size_t)i * BLOCK_BYTES, r->buffers + (size_t)i * r->stride, BLOCK_BYTES);
  return 0;
}

int eg_uring_read(void *handle, const uint64_t *blocks, unsigned n, unsigned char *output) {
  if (n && !output) return -EINVAL;
  if (handle && ((struct eg_uring*)handle)->sector_mode) return -EINVAL;
  return read_batch(handle, blocks, NULL, n, output);
}
// Borrowed pool access for the native relay. Lifetime is the reader lifetime;
// caller MUST wait for CUDA consumers/copies before another read or close.
int eg_uring_read_registered(void *handle, const uint64_t *blocks, unsigned n) {
  if (handle && ((struct eg_uring*)handle)->sector_mode) return -EINVAL;
  return read_batch(handle, blocks, NULL, n, NULL);
}
int eg_uring_read_v2(void *handle, const uint64_t *lbas, const unsigned *counts, unsigned n) {
  if (!handle || !((struct eg_uring*)handle)->sector_mode || (n && (!lbas || !counts))) return -EINVAL;
  return read_batch(handle, lbas, counts, n, NULL);
}
void *eg_uring_buffers(void *handle) {
  return handle ? ((struct eg_uring*)handle)->buffers : NULL;
}
int eg_uring_pending(void *handle) {
  return handle ? (int)((struct eg_uring*)handle)->pending : -EINVAL;
}

int eg_uring_stats(void *handle, uint64_t *output) {
  struct eg_uring *r = handle;
  if (!r) return -EINVAL;
  output[0] = r->read_requests; output[1] = r->read_bytes;
  output[2] = r->batches; output[3] = r->peak_inflight;
  return 0;
}
