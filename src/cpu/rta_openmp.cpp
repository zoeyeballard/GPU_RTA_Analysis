#include "rta_openmp.hpp"

#include <omp.h>

namespace gpu_rta {

std::vector<RtaSetResult> rta_batch_openmp(
    const Batch& batch, OpenMpSchedule schedule) {
    std::vector<RtaSetResult> results(batch.num_sets);
    // Each loop iteration owns one task set. OpenMP splits the iterations
    // across CPU threads, and static/dynamic choose how those iterations are
    // assigned to threads.
    // static: each thread gets one contiguous block of sets up front, which
    // costs nothing at run time but can leave a thread with the slow sets.
    // dynamic: threads grab sets one at a time from a shared counter, which
    // balances uneven sets at the price of that shared counter.
    // Either is safe: results is sized before the loop and iteration s
    // writes only results[s], and rta_set reads the batch without changing it.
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
