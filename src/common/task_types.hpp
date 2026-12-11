#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpu_rta {

// Why MAX_TASKS = 32: it equals the warp width, so the warp-per-set kernels
// can give every task its own lane. It also gives every set a fixed-size slot
// in the packed arrays, so an index is a multiply and an add, with no
// per-set offset table.
constexpr std::uint32_t MAX_TASKS = 32;
// Marks an empty task slot and "no failing task" in per-set results.
constexpr std::uint32_t INVALID_TASK = 0xFF;

// C is the worst-case execution time, T the period, D the relative
// deadline, all in the same integer time unit. original_index remembers the
// task's position before the generator sorted it by period.

struct Task {
    std::uint32_t C = 1;
    std::uint32_t T = 1000;
    std::uint32_t D = 1000;
    std::uint32_t original_index = 0;
};

struct TaskSet {
    std::vector<Task> tasks;
};

// The CPU-friendly form: one std::vector of tasks per set. The GPU paths
// flatten this into one of the two structure-of-arrays layouts below.
struct Batch {
    std::uint32_t num_sets = 0;
    std::uint32_t max_tasks = MAX_TASKS;
    std::vector<std::uint32_t> n;
    std::vector<std::uint32_t> target_utilization_milliqunits;
    std::vector<double> target_utilization;
    std::vector<double> actual_utilization;
    std::vector<TaskSet> sets;
};

// Both layouts hold MAX_TASKS slots for every set, and unused slots stay 0
// (or INVALID_TASK for original_index). They differ only in which index
// varies fastest in memory. Each field (C, T, D) is its own array, so a
// kernel that only needs T never pulls C into cache.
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
    // Example with 100 sets: task 2 of set 5 is at 2*100 + 5 = 205, and task 2
    // of set 6 is at 206. When thread s handles set s, the 32 threads of a
    // warp read 32 neighbouring words, which the hardware can serve as one
    // wide (coalesced) access. Used by rta_cuda.cu, the streamed session in
    // rta_gpu_session.cu (with stride = sub-chunk size) and the OpenCL port.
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
    // Example: task 2 of set 5 is at 5*32 + 2 = 162. In rta_phase5.cu lane i
    // reads task i, so the warp's 32 lanes read words 160..191, one
    // contiguous 128-byte run. In simulator_cuda.cu one thread walks all
    // tasks of its set, so the same layout keeps that thread's reads local.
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
