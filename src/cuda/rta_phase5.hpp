#pragma once

#include "rta.hpp"
#include "rta_cuda.hpp"

#include <cstdint>
#include <vector>

namespace gpu_rta {

enum class RtaPhase5Variant {
    WarpNoBin,
    WarpProxyBin,
    WarpOracleBin,
};

struct RtaPhase5Result {
    CudaRtaOutput output;
    std::uint32_t selected_block_size = 128;
};

RtaPhase5Result rta_batch_phase5(const Batch& batch,
                                 RtaPhase5Variant variant,
                                 bool streams,
                                 int block_size,
                                 bool full);

}  // namespace gpu_rta
