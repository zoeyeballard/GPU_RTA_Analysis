#pragma once

#include "kernel_info.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace gpu_rta {

template <typename Kernel>
KernelStaticInfo query_kernel_info(const char* name, Kernel kernel,
                                   int block_size) {
    KernelStaticInfo info;
    cudaFuncAttributes attributes{};
    cudaDeviceProp properties{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &info.active_blocks_per_sm, kernel, block_size, 0) !=
            cudaSuccess) {
        std::fprintf(stderr, "kernel info query failed for %s\n", name);
        std::exit(1);
    }
    const int warps_per_block = (block_size + 31) / 32;
    info.kernel = name;
    info.block_size = block_size;
    info.registers_per_thread = attributes.numRegs;
    info.local_bytes_per_thread = attributes.localSizeBytes;
    info.static_shared_bytes = attributes.sharedSizeBytes;
    info.active_warps_per_sm = info.active_blocks_per_sm * warps_per_block;
    info.max_warps_per_sm = properties.maxThreadsPerMultiProcessor / 32;
    info.theoretical_occupancy_pct =
        100.0 * info.active_warps_per_sm / info.max_warps_per_sm;
    return info;
}

}  // namespace gpu_rta
