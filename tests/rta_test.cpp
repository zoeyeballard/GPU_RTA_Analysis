#include "rta.hpp"

#include "generator.hpp"
#include "test_evidence.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "RTA test failed: %s\n", message);
        std::exit(1);
    }
}

}  // namespace

int main() {
    gpu_rta::TaskSet first{
        {{1, 4, 4, 0}, {2, 6, 6, 1}, {3, 13, 13, 2}}};
    gpu_rta::RtaSetResult first_result = gpu_rta::rta_set(first);
    require(first_result.schedulable, "three-task vector should pass");
    require(first_result.tasks.size() == 3, "three-task vector size");
    require(first_result.tasks[0].response_time == 1 &&
                first_result.tasks[1].response_time == 3 &&
                first_result.tasks[2].response_time == 10,
            "three-task vector R values must be [1,3,10]");

    gpu_rta::TaskSet second{
        {{2, 5, 5, 0}, {4, 7, 7, 1}}};
    gpu_rta::RtaSetResult second_result = gpu_rta::rta_set(second);
    // With deadline = period:
    // R1 = 2. R2 iterations are 4 -> 6 -> 8; 8 > deadline 7.
    require(!second_result.schedulable,
            "(2,5),(4,7) vector should fail at task 1");
    require(second_result.tasks[0].response_time == 2 &&
                second_result.tasks[1].response_time == 8 &&
                second_result.first_failing_task == 1,
            "(2,5),(4,7) R values must be [2,8], failing task 1");

    gpu_rta::TaskSet single{{{5, 20, 20, 0}}};
    gpu_rta::RtaSetResult single_result = gpu_rta::rta_set(single);
    require(single_result.schedulable && single_result.tasks[0].response_time == 5,
            "single-task vector");

    gpu_rta::TaskSet harmonic{
        // Workload R for this set:
        // R1=1. R2: 1 -> 2 -> 2.
        // R3: 2 -> 5 -> 7 -> 8 -> 8, so R3=8 = deadline.
        {{1, 2, 2, 0}, {1, 4, 4, 1}, {2, 8, 8, 2}}};
    gpu_rta::RtaSetResult harmonic_result = gpu_rta::rta_set(harmonic);
    require(harmonic_result.schedulable,
            "exactly-utilized harmonic set should pass");
    require(harmonic_result.tasks[0].response_time == 1 &&
                harmonic_result.tasks[1].response_time == 2 &&
                harmonic_result.tasks[2].response_time == 8,
            "harmonic R values must be [1,2,8]");

    gpu_rta::TaskSet above_one{
        {{3, 4, 4, 0}, {3, 4, 4, 1}}};
    gpu_rta::RtaSetResult above_one_result = gpu_rta::rta_set(above_one);
    require(!above_one_result.schedulable,
            "set with utilization above one should fail");

    gpu_rta::GeneratorConfig config;
    config.num_tasks = 8;
    config.period_mode = gpu_rta::PeriodMode::LogUniform;
    config.deadline_mode = gpu_rta::DeadlineMode::Implicit;
    config.num_sets = 1000000;

    for (std::uint32_t n : {4u, 8u, 16u, 32u}) {
        config.num_tasks = n;
        config.target_utilization = 0.50;
        gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        gpu_rta::Batch quarter;
        quarter.num_sets = 250000;
        quarter.n.assign(quarter.num_sets, n);
        quarter.sets.assign(batch.sets.begin(), batch.sets.begin() + 250000);

        std::vector<gpu_rta::RtaSetResult> results = gpu_rta::rta_batch(quarter);
        for (const gpu_rta::RtaSetResult& result : results) {
            require(result.schedulable,
                    "U=0.5 set violated Liu-Layland sufficient bound");
        }
    }

    std::puts("RTA hand vectors: PASS");
    std::puts("Liu-Layland cross-check: PASS (1,000,000 generated sets)");
    gpu_rta_test::append_evidence(
        "I1", "rta_test", "PASS", 250000, 4, "4;8;16;32",
        "0.50", "implicit-deadline LL bound", 1,
        "Four generated-set strata plus hand vectors passed");
    return 0;
}
