#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define READ_INLINE __host__ __device__ static inline
#else
#define READ_INLINE static inline
#endif
// Offsets and lengths are measured in 512-byte sectors.
READ_INLINE int valid_read_layout(uint64_t first, unsigned sectors, unsigned mode) {
    if (!sectors || sectors > 16) return 0;
    if ((sectors & (sectors - 1)) == 0)
        return mode == 1 && first % sectors == 0;
    return mode == 0;
}

READ_INLINE uint64_t read_offset(uint64_t word, uint64_t span, unsigned sectors, unsigned mode) {
    if (mode == 1) return (word % (span / sectors)) * sectors;
    return word % (span - sectors + 1);
}
#undef READ_INLINE
