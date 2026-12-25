#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include "uring_reader.c"
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include "read_offset.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { BATCH = 8, MAX_DEPTH = MAX_CAPACITY, MAX_THREADS = 32, MAX_SECONDS = 30,
       HIST_BINS = 64 * 8 };
static const uint64_t second = 1000000000ULL;
static const char *path;
static uint64_t first, sectors, common_start;
static unsigned bytes, depth, seconds, warmup, mode;
static pthread_barrier_t ready;
struct worker {
    unsigned rank, cpu, peak;
    uint64_t completed[MAX_SECONDS], all_completed, hist[HIST_BINS];
    uint64_t occupied_ns, latency_ns, cpu_ns;
};

static void fatal(const char *what) { perror(what); exit(1); }
static uint64_t clock_ns(clockid_t id) {
    struct timespec ts;
    if (clock_gettime(id, &ts)) fatal("clock_gettime");
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}
static uint64_t random_word(uint64_t *state) {
    uint64_t x = (*state += UINT64_C(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
static unsigned histogram_bin(uint64_t ns) {
    if (!ns) return 0;
    unsigned exp = 63U - (unsigned)__builtin_clzll(ns);
    uint64_t delta = ns - (UINT64_C(1) << exp);
    return 8 * exp + (exp >= 3 ? delta >> (exp - 3) : delta << (3 - exp));
}
static uint64_t clipped(uint64_t t, uint64_t lo, uint64_t hi) {
    return t < lo ? lo : (t > hi ? hi : t);
}
static void *run_worker(void *arg) {
    struct worker *w = arg;
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(w->cpu, &affinity);
    if (sched_setaffinity(0, sizeof affinity, &affinity)) fatal("pin CPU");
    int error = 0;
    struct eg_uring *ring = open_reader(path, sectors, depth, first, 1, 1, bytes > 8192 ? bytes : 8192, &error);
    if (!ring) { errno = error; fatal("open registered io_uring reader"); }
    unsigned available[MAX_DEPTH];
    uint64_t issued[MAX_DEPTH] = {0};
    for (unsigned i = 0; i < depth; ++i) available[i] = i;
    uint64_t random_state = UINT64_C(0xef5ba711) + w->rank * UINT64_C(0xa1de81f1);
    pthread_barrier_wait(&ready);
    pthread_barrier_wait(&ready);
    const uint64_t begin = common_start + warmup * second, end = begin + seconds * second;
    const struct timespec wake = {common_start / second, common_start % second};
    int rc;
    do { rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake, NULL); } while (rc == EINTR);
    if (rc) { errno = rc; fatal("clock_nanosleep"); }
    uint64_t t = clock_ns(CLOCK_MONOTONIC), last = t;
    uint64_t cpu_start = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    unsigned active = 0;
    while (t < end || active) {
        unsigned free_slots = depth - active;
        if (t < end && free_slots) {
            unsigned n = free_slots < BATCH ? free_slots : BATCH;
            unsigned tail = acquire(ring->sq_tail);
            uint64_t stamp = clock_ns(CLOCK_MONOTONIC);
            for (unsigned j = 0; j < n; ++j) {
                unsigned id = available[free_slots - 1 - j];
                unsigned slot = (tail + j) & *ring->sq_mask;
                uint64_t offset = read_offset(random_word(&random_state), sectors, bytes / 512, mode);
                struct io_uring_sqe *entry = &ring->sqes[slot];
                *entry = (struct io_uring_sqe){
                    .opcode = IORING_OP_READ_FIXED, .fd = ring->file_fd,
                    .off = (first + offset) * 512, .len = bytes, .buf_index = id,
                    .addr = (uintptr_t)(ring->buffers + (size_t)id * ring->stride),
                    .user_data = id
                };
                ring->sq_array[slot] = slot;
                issued[id] = stamp;
            }
            release(ring->sq_tail, tail + n);
            unsigned pending;
            while ((pending = tail + n - acquire(ring->sq_head)) != 0) {
                int submitted = syscall(__NR_io_uring_enter, ring->ring_fd, pending, 0, 0, NULL, 0);
                if (submitted < 0 && errno != EINTR && errno != EAGAIN) fatal("submit reads");
                if (submitted == 0) { errno = EIO; fatal("no submission progress"); }
            }
            t = clock_ns(CLOCK_MONOTONIC);
            w->occupied_ns += active * (clipped(t, begin, end) - clipped(last, begin, end));
            last = t;
            active += n;
            if (t >= begin && t < end && active > w->peak) w->peak = active;
            if (active < depth && t < end) continue;
        }
        if (!active) break;
        unsigned head = acquire(ring->cq_head);
        unsigned got;
        while (!(got = acquire(ring->cq_tail) - head)) {
            if (syscall(__NR_io_uring_enter, ring->ring_fd, 0, 1, IORING_ENTER_GETEVENTS, NULL, 0) < 0
                && errno != EINTR) fatal("wait for completion");
        }
        if (got > BATCH) got = BATCH;
        t = clock_ns(CLOCK_MONOTONIC);
        w->occupied_ns += active * (clipped(t, begin, end) - clipped(last, begin, end));
        last = t;
        for (unsigned j = 0; j < got; ++j) {
            struct io_uring_cqe cqe = ring->cqes[(head + j) & *ring->cq_mask];
            unsigned i = (unsigned)cqe.user_data;
            if (cqe.res != (int)bytes || cqe.user_data >= depth || !active || !issued[i]) {
                fprintf(stderr, "invalid completion: rank=%u slot=%u result=%d expected=%u\n",
                        w->rank, i, cqe.res, bytes);
                exit(1);
            }
            uint64_t latency = t - issued[i];
            issued[i] = 0;
            available[depth - active--] = i;
            ++w->all_completed;
            if (t < begin || t >= end) continue;
            ++w->completed[(t - begin) / second];
            ++w->hist[histogram_bin(latency)];
            w->latency_ns += latency;
        }
        release(ring->cq_head, head + got);
    }
    w->cpu_ns = clock_ns(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
    if (eg_uring_close(ring)) { errno = EBUSY; fatal("close io_uring"); }
    return NULL;
}
int main(int argc, char **argv) {
    if (argc < 9 || argc > 8 + MAX_THREADS) return 2;
    path = argv[1];
    first = strtoull(argv[2], NULL, 10);
    sectors = strtoull(argv[3], NULL, 10);
    bytes = atoi(argv[4]); depth = atoi(argv[5]); seconds = atoi(argv[6]); warmup = atoi(argv[7]);
    mode = bytes && (bytes & (bytes - 1)) == 0;
    unsigned threads = argc - 8;
    int valid_layout = bytes == 1048576 ? first % 2048 == 0 : valid_read_layout(first, bytes / 512, mode);
    if (!bytes || bytes % 512 || sectors < bytes / 512 || !valid_layout ||
        first >= INT64_MAX / 512 || sectors > INT64_MAX / 512 - first ||
        !depth || depth > MAX_DEPTH || !seconds || seconds > MAX_SECONDS || warmup > 30) return 2;
    static struct worker workers[MAX_THREADS];
    pthread_t ids[MAX_THREADS];
    if (pthread_barrier_init(&ready, NULL, threads + 1)) fatal("barrier init");
    for (unsigned r = 0; r < threads; ++r) {
        workers[r].rank = r;
        workers[r].cpu = atoi(argv[8+r]);
        if (workers[r].cpu >= CPU_SETSIZE) return 2;
        if ((errno = pthread_create(&ids[r], NULL, run_worker, &workers[r]))) fatal("pthread_create");
    }
    pthread_barrier_wait(&ready);
    common_start = clock_ns(CLOCK_MONOTONIC) + 20000000;
    pthread_barrier_wait(&ready);
    for (unsigned r = 0; r < threads; ++r) {
        if ((errno = pthread_join(ids[r], NULL))) fatal("pthread_join");
        struct worker *w = &workers[r];
        printf("%u %u %"PRIu64" %"PRIu64" %"PRIu64" %"PRIu64, r, w->peak,
               w->all_completed, w->occupied_ns, w->latency_ns, w->cpu_ns);
        for (unsigned i = 0; i < seconds; ++i) printf(" %"PRIu64, w->completed[i]);
        for (unsigned i = 0; i < HIST_BINS; ++i) printf(" %"PRIu64, w->hist[i]);
        puts("");
    }
    return 0;
}
