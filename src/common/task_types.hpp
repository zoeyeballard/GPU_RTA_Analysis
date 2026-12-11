#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpu_rta {

constexpr std::uint32_t MAX_TASKS = 32;
constexpr std::uint32_t INVALID_TASK = 0xFF;

struct Task {
    std::uint32_t C = 1;
    std::uint32_t T = 1000;
    std::uint32_t D = 1000;
    std::uint32_t original_index = 0;
};

struct TaskSet {
    std::vector<Task> tasks;
};

struct Batch {
    std::uint32_t num_sets = 0;
    std::uint32_t max_tasks = MAX_TASKS;
    std::vector<std::uint32_t> n;
    std::vector<std::uint32_t> target_utilization_milliqunits;
    std::vector<double> target_utilization;
    std::vector<double> actual_utilization;
    std::vector<TaskSet> sets;
};

struct TaskMajorSoA {
    std::uint32_t num_sets = 0;
    std::vector<std::uint32_t> C;
    std::vector<std::uint32_t> T;
    std::vector<std::uint32_t> D;
    std::vector<std::uint32_t> original_index;
    std::vector<std::uint32_t> n;
};

struct SetMajorSoA {
    std::uint32_t num_sets = 0;
    std::vector<std::uint32_t> C;
    std::vector<std::uint32_t> T;
    std::vector<std::uint32_t> D;
    std::vector<std::uint32_t> original_index;
    std::vector<std::uint32_t> n;
};

inline void assert_uint32_sums(const TaskSet& set) {
    std::uint64_t sum = 0;
    for (const Task& task : set.tasks) {
        sum += task.C;
        if (sum > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("task execution-time sum exceeds uint32_t");
        }
    }
}

inline TaskMajorSoA to_task_major(const Batch& batch) {
    // Task-major layout makes one task index contiguous across set indices:
    // index = task * num_sets + set. This is useful when a thread-per-set
    // kernel wants adjacent set values for the same task.
    TaskMajorSoA out;
    out.num_sets = batch.num_sets;
    const std::size_t size = static_cast<std::size_t>(MAX_TASKS) * batch.num_sets;
    out.C.assign(size, 0);
    out.T.assign(size, 0);
    out.D.assign(size, 0);
    out.original_index.assign(size, INVALID_TASK);
    out.n = batch.n;
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        for (std::uint32_t i = 0; i < batch.sets[s].tasks.size() && i < MAX_TASKS; ++i) {
            const std::size_t at = static_cast<std::size_t>(i) * batch.num_sets + s;
            const Task& task = batch.sets[s].tasks[i];
            out.C[at] = task.C;
            out.T[at] = task.T;
            out.D[at] = task.D;
            out.original_index[at] = task.original_index;
        }
    }
    return out;
}

inline SetMajorSoA to_set_major(const Batch& batch) {
    // Set-major layout keeps all tasks for one set contiguous:
    // index = set * MAX_TASKS + task. Warp and simulation kernels use this
    // layout because their lanes/threads naturally visit tasks in a set.
    SetMajorSoA out;
    out.num_sets = batch.num_sets;
    const std::size_t size = static_cast<std::size_t>(MAX_TASKS) * batch.num_sets;
    out.C.assign(size, 0);
    out.T.assign(size, 0);
    out.D.assign(size, 0);
    out.original_index.assign(size, INVALID_TASK);
    out.n = batch.n;
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        for (std::uint32_t i = 0; i < batch.sets[s].tasks.size() && i < MAX_TASKS; ++i) {
            const std::size_t at = static_cast<std::size_t>(s) * MAX_TASKS + i;
            const Task& task = batch.sets[s].tasks[i];
            out.C[at] = task.C;
            out.T[at] = task.T;
            out.D[at] = task.D;
            out.original_index[at] = task.original_index;
        }
    }
    return out;
}

inline Batch from_task_major(const TaskMajorSoA& layout) {
    Batch batch;
    batch.num_sets = layout.num_sets;
    batch.n = layout.n;
    batch.sets.resize(layout.num_sets);
    for (std::uint32_t s = 0; s < layout.num_sets; ++s) {
        const std::uint32_t n = s < layout.n.size() ? layout.n[s] : 0;
        batch.sets[s].tasks.reserve(n);
        for (std::uint32_t i = 0; i < n && i < MAX_TASKS; ++i) {
            const std::size_t at = static_cast<std::size_t>(i) * layout.num_sets + s;
            batch.sets[s].tasks.push_back(
                Task{layout.C[at], layout.T[at], layout.D[at], layout.original_index[at]});
        }
    }
    return batch;
}

inline Batch from_set_major(const SetMajorSoA& layout) {
    Batch batch;
    batch.num_sets = layout.num_sets;
    batch.n = layout.n;
    batch.sets.resize(layout.num_sets);
    for (std::uint32_t s = 0; s < layout.num_sets; ++s) {
        const std::uint32_t n = s < layout.n.size() ? layout.n[s] : 0;
        batch.sets[s].tasks.reserve(n);
        for (std::uint32_t i = 0; i < n && i < MAX_TASKS; ++i) {
            const std::size_t at = static_cast<std::size_t>(s) * MAX_TASKS + i;
            batch.sets[s].tasks.push_back(
                Task{layout.C[at], layout.T[at], layout.D[at], layout.original_index[at]});
        }
    }
    return batch;
}

}  // namespace gpu_rta
