#pragma once

#include "rta.hpp"

#include <cstdint>
#include <vector>

namespace gpu_rta {

enum class OpenMpSchedule {
    Static,
    Dynamic,
};

std::vector<RtaSetResult> rta_batch_openmp(
    const Batch& batch, OpenMpSchedule schedule);

}  // namespace gpu_rta
