#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace gpu_rta {

// Launches the Phase 4 thread-per-set RTA kernel on `stream`. Per-task
// arrays are task-major with stride num_sets. full_R/full_iterations may be
// null. CUDA-only header.
void launch_rta_thread_per_set(
    const std::uint32_t* C, const std::uint32_t* T, const std::uint32_t* D,
    const std::uint32_t* n, std::uint32_t num_sets,
    std::uint32_t* schedulable, std::uint32_t* first_failing,
    std::uint32_t* total_iterations, std::uint32_t* full_R,
    std::uint32_t* full_iterations, int block_size, cudaStream_t stream);

}  // namespace gpu_rta
