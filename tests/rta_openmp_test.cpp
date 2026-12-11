#include "generator.hpp"
#include "rta_openmp.hpp"

#include <omp.h>

#include <cstdio>
#include <cstdlib>

namespace {

bool same_result(const gpu_rta::RtaSetResult& a,
                 const gpu_rta::RtaSetResult& b) {
    if (a.schedulable != b.schedulable ||
        a.first_failing_task != b.first_failing_task ||
        a.total_iterations != b.total_iterations ||
        a.tasks.size() != b.tasks.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.tasks.size(); ++i) {
        if (a.tasks[i].response_time != b.tasks[i].response_time ||
            a.tasks[i].iterations != b.tasks[i].iterations) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    gpu_rta::GeneratorConfig config;
    config.num_sets = 100000;
    config.num_tasks = 16;
    config.target_utilization = 0.8;
    config.deadline_mode = gpu_rta::DeadlineMode::Implicit;
    const gpu_rta::Batch batch = gpu_rta::generate_batch(config);

    const std::vector<gpu_rta::RtaSetResult> serial =
        gpu_rta::rta_batch(batch);

    omp_set_num_threads(1);
    const std::vector<gpu_rta::RtaSetResult> one_static =
        gpu_rta::rta_batch_openmp(batch, gpu_rta::OpenMpSchedule::Static);
    omp_set_num_threads(4);
    const std::vector<gpu_rta::RtaSetResult> four_dynamic =
        gpu_rta::rta_batch_openmp(batch, gpu_rta::OpenMpSchedule::Dynamic);

    for (std::size_t i = 0; i < serial.size(); ++i) {
        if (!same_result(serial[i], one_static[i]) ||
            !same_result(serial[i], four_dynamic[i])) {
            std::fprintf(stderr, "OpenMP RTA mismatch at set %zu\n", i);
            return 1;
        }
    }

    std::puts("OpenMP RTA: PASS (100,000 sets, static/dynamic, 1/4 threads)");
    return 0;
}
