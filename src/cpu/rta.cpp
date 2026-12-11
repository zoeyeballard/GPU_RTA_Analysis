#include "rta.hpp"

#include <limits>
#include <stdexcept>

namespace gpu_rta {

RtaTaskResult rta_task(const std::vector<Task>& tasks, std::uint32_t task_index) {
    // Fixed-point RTA starts with the task's own execution time. It then
    // repeatedly adds higher-priority interference until the answer repeats.
    if (task_index >= tasks.size() || task_index >= MAX_TASKS) {
        throw std::invalid_argument("invalid task index");
    }

    const Task& task = tasks[task_index];
    std::uint32_t response = task.C;
    std::uint32_t iterations = 0;

    for (;;) {
        std::uint64_t next = task.C;
        // Tasks j = 0..task_index-1 are the higher-priority tasks.
        for (std::uint32_t j = 0; j < task_index; ++j) {
            // ceil(response_time / period) counts jobs of this higher-priority
            // task that can interfere during the current response-time window.
            const std::uint64_t ceil_interference =
                (static_cast<std::uint64_t>(response) + tasks[j].T - 1) /
                tasks[j].T;
            const std::uint64_t contribution =
                ceil_interference * tasks[j].C;
            if (contribution > std::numeric_limits<std::uint32_t>::max() ||
                next > std::numeric_limits<std::uint32_t>::max() - contribution) {
                throw std::overflow_error("RTA intermediate sum exceeds uint32_t");
            }
            next += contribution;
        }

        ++iterations;
        if (next > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("RTA response time exceeds uint32_t");
        }
        if (next > task.D) {
            RtaTaskResult result;
            result.response_time = static_cast<std::uint32_t>(next);
            result.iterations = iterations;
            return result;
        }
        if (static_cast<std::uint32_t>(next) == response) {
            // The fixed-point equation stopped changing, so this is the
            // schedulability answer for this task.
            RtaTaskResult result;
            result.response_time = response;
            result.iterations = iterations;
            return result;
        }
        response = static_cast<std::uint32_t>(next);
    }
}

RtaSetResult rta_set(const TaskSet& set) {
    RtaSetResult result;
    result.tasks.reserve(set.tasks.size());
    for (std::uint32_t i = 0; i < set.tasks.size(); ++i) {
        RtaTaskResult task_result = rta_task(set.tasks, i);
        result.total_iterations += task_result.iterations;
        result.tasks.push_back(task_result);
        if (task_result.response_time > set.tasks[i].D &&
            result.schedulable) {
            result.schedulable = false;
            result.first_failing_task = i;
        }
    }
    return result;
}

std::vector<RtaSetResult> rta_batch(const Batch& batch) {
    std::vector<RtaSetResult> results;
    results.reserve(batch.num_sets);
    for (const TaskSet& set : batch.sets) {
        results.push_back(rta_set(set));
    }
    return results;
}

}  // namespace gpu_rta
