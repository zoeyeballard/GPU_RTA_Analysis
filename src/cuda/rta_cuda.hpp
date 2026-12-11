#pragma once

#include "rta.hpp"
#include "task_types.hpp"

#include <cstdint>
#include <vector>

namespace gpu_rta {

struct CudaRtaTiming {
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
};

struct CudaRtaOutput {
    std::vector<RtaSetResult> sets;
    CudaRtaTiming timing;
};

CudaRtaOutput rta_batch_cuda(const Batch& batch, int block_size,
                              bool full);

}  // namespace gpu_rta
