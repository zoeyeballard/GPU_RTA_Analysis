#include "rta_openmp.hpp"

#include <omp.h>

namespace gpu_rta {

std::vector<RtaSetResult> rta_batch_openmp(
    const Batch& batch, OpenMpSchedule schedule) {
    std::vector<RtaSetResult> results(batch.num_sets);
    if (schedule == OpenMpSchedule::Static) {
#pragma omp parallel for schedule(static)
        for (std::int64_t s = 0;
             s < static_cast<std::int64_t>(batch.num_sets); ++s) {
            results[s] = rta_set(batch.sets[s]);
        }
    } else {
#pragma omp parallel for schedule(dynamic)
        for (std::int64_t s = 0;
             s < static_cast<std::int64_t>(batch.num_sets); ++s) {
            results[s] = rta_set(batch.sets[s]);
        }
    }
    return results;
}

}  // namespace gpu_rta
