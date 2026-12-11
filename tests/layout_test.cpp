#include "task_types.hpp"

#include <cstdio>

int main() {
    gpu_rta::Batch batch;
    batch.num_sets = 3;
    batch.n = {4, 2, 1};
    batch.sets.resize(3);
    batch.sets[0].tasks = {{1, 4, 4, 0}, {2, 6, 6, 1},
                           {3, 13, 13, 2}, {4, 20, 20, 3}};
    batch.sets[1].tasks = {{5, 10, 10, 0}, {6, 12, 12, 1}};
    batch.sets[2].tasks = {{7, 15, 15, 0}};

    const gpu_rta::TaskMajorSoA task_major = gpu_rta::to_task_major(batch);
    const gpu_rta::Batch from_tasks = gpu_rta::from_task_major(task_major);
    const gpu_rta::SetMajorSoA set_major = gpu_rta::to_set_major(batch);
    const gpu_rta::Batch from_sets = gpu_rta::from_set_major(set_major);

    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        if (batch.sets[s].tasks.size() != from_tasks.sets[s].tasks.size() ||
            batch.sets[s].tasks.size() != from_sets.sets[s].tasks.size()) {
            std::fprintf(stderr, "layout round-trip size mismatch\n");
            return 1;
        }
        for (std::size_t i = 0; i < batch.sets[s].tasks.size(); ++i) {
            const gpu_rta::Task& expected = batch.sets[s].tasks[i];
            const gpu_rta::Task& task_result = from_tasks.sets[s].tasks[i];
            const gpu_rta::Task& set_result = from_sets.sets[s].tasks[i];
            if (expected.C != task_result.C || expected.T != task_result.T ||
                expected.D != task_result.D || expected.original_index != task_result.original_index ||
                expected.C != set_result.C || expected.T != set_result.T ||
                expected.D != set_result.D || expected.original_index != set_result.original_index) {
                std::fprintf(stderr, "layout round-trip content mismatch\n");
                return 1;
            }
        }
    }

    std::puts("Layout test: PASS");
    return 0;
}
