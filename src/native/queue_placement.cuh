#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

struct Placement {
    int dynamic_bytes;
    int active_blocks;
};

inline void placement_check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class Kernel>
Placement placement(Kernel kernel, int gpu, bool separate) {
    int per_sm, opt_in;
    cudaFuncAttributes attr{};
    placement_check(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, gpu));
    placement_check(cudaDeviceGetAttribute(&opt_in, cudaDevAttrMaxSharedMemoryPerBlockOptin, gpu));
    placement_check(cudaFuncGetAttributes(&attr, kernel));
    // Round UP past half an SM even when the static allocation is zero.
    const int bytes = (per_sm / 2 / 1024 + 1) * 1024;
    if (bytes + static_cast<int>(attr.sharedSizeBytes) > opt_in)
        throw std::runtime_error("two-SM experiment exceeds shared memory per block");
    // Identical kernel attributes in both arms. Only launch-time reservation varies.
    placement_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    Placement p{separate ? bytes : 0, 0};
    placement_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p.active_blocks, kernel, 32, p.dynamic_bytes));
    if (separate ? p.active_blocks != 1 : p.active_blocks < 2)
        throw std::runtime_error("unexpected CUDA occupancy for this comparison");
    return p;
}
