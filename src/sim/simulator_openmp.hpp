#pragma once

#include "simulator.hpp"

#include <vector>

namespace gpu_rta {

std::vector<SetSimulationResult> simulate_batch_openmp(
    const Batch& batch,
    const SimulationConfig& config,
    const QuantileTable& table);

}  // namespace gpu_rta
