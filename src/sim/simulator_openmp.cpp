#include "simulator_openmp.hpp"

#include <omp.h>

namespace gpu_rta {

std::vector<SetSimulationResult> simulate_batch_openmp(
    const Batch& batch,
    const SimulationConfig& config,
    const QuantileTable& table) {
    std::vector<SetSimulationResult> output(batch.num_sets);
    // Independent task sets are the natural OpenMP unit of work. Each thread
    // runs simulate_set for one set and writes only that set's result slot.
#pragma omp parallel for schedule(static)
    for (std::int64_t signed_set = 0;
         signed_set < static_cast<std::int64_t>(batch.num_sets);
         ++signed_set) {
        const std::uint32_t set =
            static_cast<std::uint32_t>(signed_set);
        output[set] =
            simulate_set(batch.sets[set], set, config, table);
    }
    return output;
}

}  // namespace gpu_rta
