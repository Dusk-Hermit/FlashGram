/* Linux native AIO, one pinned submit/reap thread and context per issuer.
 * Each thread owns its pages. Only PREAD requests can be constructed. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/aio_abi.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { BATCH = 8, MAX_DEPTH = 512, MAX_THREADS = 32, MAX_SECONDS = 30,
       HIST_BINS = 64 * 8 };
static const uint64_t second = 1000000000ULL;
static const char *path;
static uint64_t first, sectors, common_start;
static unsigned bytes, depth, seconds, warmup;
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
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) fatal("open direct read");
    aio_context_t ctx = 0;
    if (syscall(SYS_io_setup, depth, &ctx)) fatal("io_setup");
    void *pages;
    if ((errno = posix_memalign(&pages, 4096, depth * 4096))) fatal("aligned buffers");
    memset(pages, 0, depth * 4096);
    struct iocb slots[MAX_DEPTH] = {0};
    unsigned available[MAX_DEPTH];
    uint64_t issued[MAX_DEPTH];
    for (unsigned i = 0; i < depth; ++i) {
        slots[i].aio_data = i;
        slots[i].aio_lio_opcode = IOCB_CMD_PREAD;
        slots[i].aio_fildes = fd;
        slots[i].aio_buf = (uintptr_t)pages + i * 4096;
        slots[i].aio_nbytes = bytes;
        available[i] = i;
    }
    uint64_t random_state = UINT64_C(0xef5ba711) + w->rank * UINT64_C(0xa1de81f1);
    const uint64_t starts = sectors - bytes / 512 + 1;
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
            struct iocb *list[BATCH];
            unsigned n = free_slots < BATCH ? free_slots : BATCH;
            uint64_t next_state = random_state;
            for (unsigned j = 0; j < n; ++j) {
                list[j] = &slots[available[free_slots - 1 - j]];
                uint64_t lba = first + random_word(&next_state) % starts;
                list[j]->aio_offset = (int64_t)(lba * 512);
            }
            uint64_t stamp = clock_ns(CLOCK_MONOTONIC);
            long accepted = syscall(SYS_io_submit, ctx, n, list);
            if (accepted < 0) {
                if (errno != EINTR && errno != EAGAIN) fatal("io_submit");
                accepted = 0;
            }
            t = clock_ns(CLOCK_MONOTONIC);
            w->occupied_ns += active * (clipped(t, begin, end) - clipped(last, begin, end));
            last = t;
            for (long j = 0; j < accepted; ++j) issued[list[j]->aio_data] = stamp;
            if (accepted == (long)n) random_state = next_state;
            else for (long j = 0; j < accepted; ++j) random_word(&random_state);
            active += accepted;
            if (t >= begin && t < end && active > w->peak) w->peak = active;
            if (!active || (active < depth && accepted && t < end)) continue;
        }
        if (!active) break;
        struct io_event events[BATCH];
        struct timespec timeout = {10, 0};
        long got = syscall(SYS_io_getevents, ctx, 1, BATCH, events, &timeout);
        if (got < 0 && errno == EINTR) { t = clock_ns(CLOCK_MONOTONIC); continue; }
        if (got <= 0) fatal("io_getevents failed or timed out");
        t = clock_ns(CLOCK_MONOTONIC);
        w->occupied_ns += active * (clipped(t, begin, end) - clipped(last, begin, end));
        last = t;
        for (long j = 0; j < got; ++j) {
            unsigned i = events[j].data;
            if (events[j].res != bytes || events[j].res2 || i >= depth || !active) {
                fprintf(stderr, "READ failed/short rank=%u result=%lld expected=%u\n",
                        w->rank, (long long)events[j].res, bytes);
                exit(1);
            }
            available[depth - active--] = i;
            ++w->all_completed;
            if (t < begin || t >= end) continue;
            uint64_t latency = t - issued[i];
            ++w->completed[(t - begin) / second];
            ++w->hist[histogram_bin(latency)];
            w->latency_ns += latency;
        }
    }
    w->cpu_ns = clock_ns(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
    if (syscall(SYS_io_destroy, ctx)) fatal("io_destroy");
    close(fd);
    free(pages);
    return NULL;
}
int main(int argc, char **argv) {
    if (argc < 9 || argc > 8 + MAX_THREADS) return 2;
    path = argv[1];
    first = strtoull(argv[2], NULL, 10);
    sectors = strtoull(argv[3], NULL, 10);
    bytes = atoi(argv[4]); depth = atoi(argv[5]); seconds = atoi(argv[6]); warmup = atoi(argv[7]);
    unsigned threads = argc - 8;
    if (!bytes || bytes % 512 || bytes > 2048 || sectors < bytes / 512 ||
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
