#pragma once

#include <cstddef>

namespace gpu_rta {

// Static, compiler/runtime-derived kernel properties. Theoretical occupancy
// comes from cudaOccupancyMaxActiveBlocksPerMultiprocessor (registers,
// shared memory and block size); it needs no performance counters. Achieved
// occupancy and other runtime metrics require Nsight Compute.
struct KernelStaticInfo {
    const char* kernel = "";
    int block_size = 0;
    int registers_per_thread = 0;
    std::size_t local_bytes_per_thread = 0;  // stack frame / local arrays
    std::size_t static_shared_bytes = 0;
    int active_blocks_per_sm = 0;
    int active_warps_per_sm = 0;
    int max_warps_per_sm = 0;
    double theoretical_occupancy_pct = 0.0;
};

KernelStaticInfo rta_thread_per_set_kernel_info(int block_size);
KernelStaticInfo rta_warp_per_set_kernel_info(int block_size);
KernelStaticInfo simulator_thread_trial_kernel_info(int block_size);
KernelStaticInfo simulator_warp_set_kernel_info(int block_size);
KernelStaticInfo reduce_trials_kernel_info(int block_size);

}  // namespace gpu_rta
