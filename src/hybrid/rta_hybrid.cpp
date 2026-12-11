#include "rta_hybrid.hpp"

#include "rta.hpp"

#include <nvtx3/nvToolsExt.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <thread>

namespace gpu_rta {

namespace {

using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
}

}  // namespace

void rta_range_openmp(const Batch& batch, std::uint32_t begin,
                      std::uint32_t end, int threads, bool full,
                      RtaCompactResults& out) {
#pragma omp parallel for schedule(static) num_threads(threads)
    // OpenMP gives a disjoint range of set indices to CPU threads.
    for (std::int64_t s = begin; s < static_cast<std::int64_t>(end); ++s) {
        // Mirrors rta_set(): every task is analyzed; the first failing task
        // is the lowest index whose response exceeds its deadline.
        const std::vector<Task>& tasks = batch.sets[s].tasks;
        std::uint32_t schedulable = 1;
        std::uint32_t failing = INVALID_TASK;
        std::uint32_t total = 0;
        for (std::uint32_t i = 0; i < tasks.size(); ++i) {
            const RtaTaskResult task = rta_task(tasks, i);
            total += task.iterations;
            if (full) {
                const std::size_t at =
                    static_cast<std::size_t>(s) * MAX_TASKS + i;
                out.response[at] = task.response_time;
                out.iterations[at] = task.iterations;
            }
            if (task.response_time > tasks[i].D && schedulable) {
                schedulable = 0;
                failing = i;
            }
        }
        out.schedulable[s] = schedulable;
        out.first_failing[s] = failing;
        out.total_iterations[s] = total;
    }
}

HybridRtaSession::HybridRtaSession(std::uint32_t max_sets,
                                   const HybridRtaConfig& config)
    : config_(config),
      gpu_(new CudaRtaStreamSession(max_sets, config.full, config.block_size,
                                    config.streams, config.subchunks)) {
    if (config_.cpu_threads <= 0) {
        config_.cpu_threads = omp_get_max_threads();
    }
}

HybridRtaSession::~HybridRtaSession() = default;

std::uint32_t HybridRtaSession::cpu_share(std::uint32_t num_sets,
                                          double cpu_fraction) {
    if (!(cpu_fraction >= 0.0 && cpu_fraction <= 1.0)) {
        throw std::invalid_argument("cpu_fraction must be in [0, 1]");
    }
    return static_cast<std::uint32_t>(
        std::llround(cpu_fraction * static_cast<double>(num_sets)));
}

HybridRtaTiming HybridRtaSession::run(const Batch& batch, double cpu_fraction,
                                      RtaCompactResults& out) {
    HybridRtaTiming timing;
    // NVTX ranges (no-ops unless a profiler is attached) label each run and
    // the two shares so an Nsight Systems timeline shows their overlap.
    char label[48];
    std::snprintf(label, sizeof(label), "hybrid_run f=%.3f", cpu_fraction);
    nvtxRangePushA(label);
    const auto start = Clock::now();
    out.resize(batch.num_sets, config_.full);
    timing.cpu_sets = cpu_share(batch.num_sets, cpu_fraction);
    timing.gpu_sets = batch.num_sets - timing.cpu_sets;
    const std::uint32_t split = timing.gpu_sets;
    // GPU sets occupy [0, split). CPU sets follow at [split, num_sets).

    std::exception_ptr gpu_error;
    std::thread gpu_thread;
    if (timing.gpu_sets != 0) {
        gpu_thread = std::thread([&] {
            try {
                nvtxRangePushA("gpu_share");
                const auto gpu_start = Clock::now();
                timing.gpu = gpu_->run(batch, 0, split, out);
                timing.gpu_ms = since_ms(gpu_start);
                nvtxRangePop();
            } catch (...) {
                gpu_error = std::current_exception();
            }
        });
    }
    if (timing.cpu_sets != 0) {
        // This call runs on the main C++ thread while the GPU thread is
        // independently driving CUDA, so CPU and GPU shares overlap.
        nvtxRangePushA("cpu_share");
        const auto cpu_start = Clock::now();
        rta_range_openmp(batch, split, batch.num_sets, config_.cpu_threads,
                         config_.full, out);
        timing.cpu_ms = since_ms(cpu_start);
        nvtxRangePop();
    }
    if (gpu_thread.joinable()) {
        gpu_thread.join();
    }
    if (gpu_error) {
        std::rethrow_exception(gpu_error);
    }
    timing.wall_ms = since_ms(start);
    nvtxRangePop();
    return timing;
}

}  // namespace gpu_rta
