#pragma once

#include "task_types.hpp"

#include <cstdint>
#include <vector>

namespace gpu_rta {

struct RtaTaskResult {
    std::uint32_t response_time = 0;
    std::uint32_t iterations = 0;
};

struct RtaSetResult {
    bool schedulable = true;
    std::uint32_t first_failing_task = INVALID_TASK;
    std::uint32_t total_iterations = 0;
    std::vector<RtaTaskResult> tasks;
};

RtaTaskResult rta_task(const std::vector<Task>& tasks, std::uint32_t task_index);
RtaSetResult rta_set(const TaskSet& set);
std::vector<RtaSetResult> rta_batch(const Batch& batch);

}  // namespace gpu_rta
