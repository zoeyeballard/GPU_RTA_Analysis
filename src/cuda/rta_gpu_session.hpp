#pragma once

#include "task_types.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace gpu_rta {

// Per-set RTA outputs in original set order, without per-set heap objects.
// response/iterations are set-major [set * MAX_TASKS + task] and are only
// filled in full mode.
struct RtaCompactResults {
    std::vector<std::uint32_t> schedulable;
    std::vector<std::uint32_t> first_failing;
    std::vector<std::uint32_t> total_iterations;
    std::vector<std::uint32_t> response;
    std::vector<std::uint32_t> iterations;

    void resize(std::uint32_t num_sets, bool full) {
        schedulable.assign(num_sets, 0);
        first_failing.assign(num_sets, 0);
        total_iterations.assign(num_sets, 0);
        const std::size_t per_task =
            full ? static_cast<std::size_t>(num_sets) * MAX_TASKS : 0;
        response.assign(per_task, 0);
        iterations.assign(per_task, 0);
    }
};

struct CudaStreamTiming {
    double h2d_ms = 0.0;     // summed over sub-chunks (may overlap)
    double kernel_ms = 0.0;  // summed over sub-chunks
    double d2h_ms = 0.0;     // summed over sub-chunks
};

// Reusable thread-per-set CUDA RTA pipeline: pinned host staging buffers and
// device buffers are allocated once; each run() splits its range into
// sub-chunks issued round-robin over CUDA streams, so host packing of one
// sub-chunk overlaps H2D/kernel/D2H of the previous ones.
class CudaRtaStreamSession {
public:
    CudaRtaStreamSession(std::uint32_t max_sets, bool full,
                         int block_size = 128, std::uint32_t streams = 2,
                         std::uint32_t subchunks = 4);
    ~CudaRtaStreamSession();
    CudaRtaStreamSession(const CudaRtaStreamSession&) = delete;
    CudaRtaStreamSession& operator=(const CudaRtaStreamSession&) = delete;

    // Analyzes sets [begin, end) of batch and writes their results to out at
    // the same set indices. out must already be sized for the batch.
    CudaStreamTiming run(const Batch& batch, std::uint32_t begin,
                         std::uint32_t end, RtaCompactResults& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpu_rta
