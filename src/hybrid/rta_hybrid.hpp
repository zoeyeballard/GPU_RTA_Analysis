#pragma once

#include "rta_gpu_session.hpp"
#include "task_types.hpp"

#include <cstdint>
#include <memory>

namespace gpu_rta {

struct HybridRtaConfig {
    int cpu_threads = 0;  // OpenMP threads for the CPU share; 0 = omp max
    int block_size = 128;
    std::uint32_t streams = 2;
    std::uint32_t subchunks = 4;
    bool full = false;  // also produce per-task response/iteration counts
};

struct HybridRtaTiming {
    std::uint32_t cpu_sets = 0;
    std::uint32_t gpu_sets = 0;
    double cpu_ms = 0.0;   // wall time of the OpenMP share
    double gpu_ms = 0.0;   // wall time of the GPU driver thread
    double wall_ms = 0.0;  // whole batch: split, both shares, join
    CudaStreamTiming gpu;  // device-side event sums for the GPU share
};

// Splits each batch: the first (1 - cpu_fraction) of the sets go to the
// streamed CUDA session on a driver thread, the rest are analyzed at the same
// time by OpenMP threads. Both write into the same result arrays at the
// original set indices, so the merged output is in original order.
class HybridRtaSession {
public:
    HybridRtaSession(std::uint32_t max_sets, const HybridRtaConfig& config);
    ~HybridRtaSession();

    HybridRtaTiming run(const Batch& batch, double cpu_fraction,
                        RtaCompactResults& out);

    // Number of sets of an n-set batch that a given fraction assigns to the
    // CPU (rounded to nearest).
    static std::uint32_t cpu_share(std::uint32_t num_sets,
                                   double cpu_fraction);

private:
    HybridRtaConfig config_;
    std::unique_ptr<CudaRtaStreamSession> gpu_;
};

// The CPU share alone: rta_set semantics without per-set heap allocation.
void rta_range_openmp(const Batch& batch, std::uint32_t begin,
                      std::uint32_t end, int threads, bool full,
                      RtaCompactResults& out);

}  // namespace gpu_rta
