#include "rta.hpp"

#include "generator.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    bool full = false;
    std::uint32_t num_sets = 1000;
    std::uint32_t num_tasks = 8;
    double utilization = 0.8;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full") == 0) {
            full = true;
        } else if (std::strcmp(argv[i], "--sets") == 0 && i + 1 < argc) {
            num_sets = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (std::strcmp(argv[i], "--tasks") == 0 && i + 1 < argc) {
            num_tasks = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (std::strcmp(argv[i], "--utilization") == 0 && i + 1 < argc) {
            utilization = std::stod(argv[++i]);
        } else {
            std::cerr << "unknown argument: " << argv[i] << "\n";
            return 2;
        }
    }

    gpu_rta::GeneratorConfig config;
    config.num_sets = num_sets;
    config.num_tasks = num_tasks;
    config.target_utilization = utilization;
    config.deadline_mode = gpu_rta::DeadlineMode::Implicit;
    gpu_rta::Batch batch = gpu_rta::generate_batch(config);
    std::vector<gpu_rta::RtaSetResult> results = gpu_rta::rta_batch(batch);

    std::uint32_t schedulable = 0;
    for (std::size_t s = 0; s < results.size(); ++s) {
        const gpu_rta::RtaSetResult& result = results[s];
        schedulable += result.schedulable ? 1 : 0;
        if (full) {
            std::cout << "set=" << s
                      << " schedulable=" << result.schedulable
                      << " first_failing_task=" << result.first_failing_task
                      << " total_iterations=" << result.total_iterations;
            for (std::size_t i = 0; i < result.tasks.size(); ++i) {
                std::cout << " task_" << i << "_R=" << result.tasks[i].response_time
                          << "_iterations=" << result.tasks[i].iterations;
            }
            std::cout << "\n";
        }
    }
    if (!full) {
        std::cout << "sets=" << num_sets
                  << " schedulable=" << schedulable << "\n";
    }
    return 0;
}
