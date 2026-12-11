#include "generator.hpp"
#include "test_evidence.hpp"

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

bool equals_exact(const gpu_rta::Batch& a, const gpu_rta::Batch& b) {
    if (a.num_sets != b.num_sets || a.n != b.n ||
        a.actual_utilization != b.actual_utilization) {
        return false;
    }
    for (std::uint32_t s = 0; s < a.num_sets; ++s) {
        if (a.sets[s].tasks.size() != b.sets[s].tasks.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.sets[s].tasks.size(); ++i) {
            const gpu_rta::Task& x = a.sets[s].tasks[i];
            const gpu_rta::Task& y = b.sets[s].tasks[i];
            if (x.C != y.C || x.T != y.T || x.D != y.D ||
                x.original_index != y.original_index) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    gpu_rta::GeneratorConfig config;
    config.num_sets = 100000;
    config.num_tasks = 8;
    config.period_min = 1000;
    config.period_max = 100000;
    config.period_mode = gpu_rta::PeriodMode::LogUniform;
    config.deadline_mode = gpu_rta::DeadlineMode::Constrained;

    for (double target : {0.50, 0.80, 0.95}) {
        config.target_utilization = target;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        double mean_actual = 0.0;
        for (double utilization : batch.actual_utilization) {
            mean_actual += utilization;
        }
        mean_actual /= static_cast<double>(batch.actual_utilization.size());

        if (std::abs(mean_actual - target) > 0.005) {
            std::cerr << "mean actual utilization outside tolerance at target "
                      << target << ": " << mean_actual << "\n";
            return 1;
        }

        for (const gpu_rta::TaskSet& set : batch.sets) {
            if (set.tasks.size() != config.num_tasks) {
                std::cerr << "wrong task count\n";
                return 1;
            }
            std::uint32_t previous_period = 0;
            for (std::size_t i = 0; i < set.tasks.size(); ++i) {
                const gpu_rta::Task& task = set.tasks[i];
                if (task.C < 1 || task.D > task.T ||
                    task.T < config.period_min || task.T > config.period_max ||
                    task.C > task.T || task.D < task.C) {
                    std::cerr << "invalid generated task\n";
                    return 1;
                }
                if (i > 0 && task.T < previous_period) {
                    std::cerr << "tasks are not sorted by RM priority\n";
                    return 1;
                }
                previous_period = task.T;
            }
        }
        std::cout << "Generator target=" << std::fixed << std::setprecision(2)
                  << target << " mean_actual=" << std::setprecision(6)
                  << mean_actual << ": PASS\n";
    }

    config.num_sets = 20000;
    config.target_utilization = 0.8;

    omp_set_num_threads(1);
    const gpu_rta::Batch one_thread = gpu_rta::generate_batch(config);
    omp_set_num_threads(4);
    const gpu_rta::Batch four_threads = gpu_rta::generate_batch(config);
    if (!equals_exact(one_thread, four_threads)) {
        std::cerr << "thread-count reproducibility mismatch\n";
        return 1;
    }

    std::puts("Thread reproducibility: PASS");
    gpu_rta_test::append_evidence(
        "I5", "generator_test", "PASS", 20000, 1, "8",
        "0.80", "task-set generation", 1,
        "Identical batches at 1 and 4 OpenMP threads");
    return 0;
}
