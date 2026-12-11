#pragma once

#include "simulator.hpp"
#include "task_types.hpp"
#include "trial_reduction.hpp"

#include <cstdint>
#include <vector>

namespace gpu_rta {

enum class SimulatorCudaMapping {
    ThreadPerTrial,
    WarpPerSet,
};

enum class SimulatorCudaBinning {
    None,
    EventEstimate,
    OracleEventCount,
};

enum class SimulatorCudaRng {
    CounterBased,
    CuRandPhilox,
};

struct SimulatorCudaOutput {
    std::vector<SetSimulationResult> sets;
    std::vector<std::uint32_t> event_counts;
    std::vector<std::uint32_t> set_order;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;  // simulation kernel + per-set reduction
    double reduce_ms = 0.0;  // per-set reduction only (subset of kernel_ms)
    double d2h_ms = 0.0;
};

SimulatorCudaOutput simulate_batch_cuda(
    const Batch& batch,
    const SimulationConfig& config,
    const QuantileTable& table,
    SimulatorCudaMapping mapping,
    SimulatorCudaBinning binning = SimulatorCudaBinning::None,
    std::uint32_t block_size = 256,
    SimulatorCudaRng rng = SimulatorCudaRng::CounterBased,
    SimulatorCudaReduction reduction = SimulatorCudaReduction::Cub);

inline SimulatorCudaOutput simulate_batch_cuda(
    const Batch& batch,
    const SimulationConfig& config,
    const QuantileTable& table,
    SimulatorCudaMapping mapping,
    bool bin_by_event_estimate,
    std::uint32_t block_size = 256) {
    return simulate_batch_cuda(
        batch, config, table, mapping,
        bin_by_event_estimate
            ? SimulatorCudaBinning::EventEstimate
            : SimulatorCudaBinning::None,
        block_size);
}

}  // namespace gpu_rta
