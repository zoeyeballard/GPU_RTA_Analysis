#pragma once

#include <cstddef>
#include <cstdint>

namespace gpu_rta {

// Per-set reduction of per-trial simulator outputs. Trial t of set s is stored
// at index s * trials + t, so every set is one contiguous segment.
enum class SimulatorCudaReduction {
    Cub,           // cub::DeviceSegmentedReduce::Reduce, one fused pass
    CustomKernel,  // original reduce_trials_kernel (one thread per set)
};

struct TrialReductionBuffers {
    const std::uint32_t* trial_jobs = nullptr;
    const std::uint32_t* trial_misses = nullptr;
    const std::uint32_t* trial_events = nullptr;
    std::uint32_t* set_jobs = nullptr;
    std::uint32_t* set_misses = nullptr;
    std::uint32_t* set_trials_with_miss = nullptr;
    std::uint32_t* set_max_events = nullptr;
};

// Device temporary storage needed by launch_trial_reduction (0 for custom).
std::size_t trial_reduction_temp_bytes(SimulatorCudaReduction reduction,
                                       std::uint32_t num_sets,
                                       std::uint32_t trials);

// Enqueues the reduction on the default stream. All pointers are device
// pointers; d_temp must hold trial_reduction_temp_bytes(...) bytes.
void launch_trial_reduction(SimulatorCudaReduction reduction,
                            const TrialReductionBuffers& buffers,
                            std::uint32_t num_sets,
                            std::uint32_t trials,
                            void* d_temp,
                            std::size_t temp_bytes);

const char* reduction_name(SimulatorCudaReduction reduction);

}  // namespace gpu_rta
