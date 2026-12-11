#include "simulator_cuda.hpp"
#include "kernel_info_impl.cuh"

#include "rng.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <utility>
#include <vector>

namespace gpu_rta {

namespace {

#define CUDA_SIM_CHECK(call)                                                \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA simulator error %s:%d: %s\n",         \
                          __FILE__, __LINE__, cudaGetErrorString(error));   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// The device helpers below copy the CPU versions in src/sim/simulator.cpp
// operation for operation, so that with the counter-based RNG a GPU trial
// produces exactly the same job count, misses and event count as the CPU.
__device__ double cuda_clamp01(double value) {
    return value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
}

__device__ double cuda_sample_quantile(
    const double* table, double u) {
    u = cuda_clamp01(u);
    double position = u * (QUANTILE_COUNT - 1);
    std::uint32_t lower =
        static_cast<std::uint32_t>(floor(position));
    std::uint32_t upper =
        static_cast<std::uint32_t>(ceil(position));
    double blend = position - lower;
    return table[lower] * (1.0 - blend) + table[upper] * blend;
}

__device__ std::uint32_t cuda_actual_time(
    const double* table, double u, std::uint32_t wcet) {
    double fraction = cuda_sample_quantile(table, u);
    std::uint32_t actual =
        static_cast<std::uint32_t>(max(1.0, round(fraction * wcet)));
    return actual < wcet ? actual : wcet;
}

__device__ std::uint32_t cuda_highest_ready(
    const std::uint32_t* remaining, std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i) {
        if (remaining[i] != 0) {
            return i;
        }
    }
    return INVALID_TASK;
}

__device__ std::uint32_t cuda_earliest_deadline(
    const std::uint32_t* remaining,
    const std::uint32_t* deadline,
    std::uint32_t count) {
    std::uint32_t earliest = UINT32_MAX;
    for (std::uint32_t i = 0; i < count; ++i) {
        if (remaining[i] != 0 && deadline[i] < earliest) {
            earliest = deadline[i];
        }
    }
    return earliest;
}

__device__ void simulate_cuda_trial(
    const std::uint32_t* C,
    const std::uint32_t* T,
    const std::uint32_t* D,
    std::uint32_t n,
    std::uint32_t set_id,
    std::uint32_t trial_id,
    std::uint64_t seed,
    std::uint32_t mode,
    std::uint32_t rng_mode,
    std::uint32_t trials,
    std::uint32_t horizon,
    const double* quantiles,
    std::uint32_t& total_jobs,
    std::uint32_t& total_misses,
    std::uint32_t& event_count) {
    // This is the device-side mirror of the serial event simulation:
    // arrays track remaining execution, release times, and deadlines locally
    // because every GPU trial needs its own private state.
    // These four arrays are indexed by runtime values (running, i), so the
    // compiler likely cannot keep them in registers and places them in
    // per-thread local memory. 4 arrays * MAX_TASKS * 4 bytes = 512 bytes, which matches
    // local_bytes_per_thread for both simulator kernels in
    // results/profiling/phase10_theoretical_occupancy.csv (inferred link).
    std::uint32_t remaining[MAX_TASKS] = {};
    std::uint32_t next_release[MAX_TASKS] = {};
    std::uint32_t deadline[MAX_TASKS] = {};
    std::uint32_t job_id[MAX_TASKS] = {};
    std::uint32_t running = INVALID_TASK;
    std::uint32_t running_completion = 0;
    std::uint32_t time = 0;
    std::uint32_t previous_time = 0;
    curandStatePhilox4_32_10_t philox;
    if (mode == 1 && rng_mode == 1) {
        const std::uint64_t sequence =
            static_cast<std::uint64_t>(set_id) * trials + trial_id;
        curand_init(seed, sequence, 0, &philox);
    }
    total_jobs = 0;
    total_misses = 0;
    event_count = 0;

    for (;;) {
        ++event_count;
        // Advance remaining time for the currently running task, then expire
        // jobs whose deadline is at or before the current event time.

        if (running != INVALID_TASK && time > previous_time) {
            std::uint32_t elapsed = time - previous_time;
            if (elapsed >= remaining[running]) {
                remaining[running] = 0;
            } else {
                remaining[running] -= elapsed;
            }
        }
        previous_time = time;

        if (running != INVALID_TASK &&
            running_completion == time) {
            remaining[running] = 0;
            running = INVALID_TASK;
            running_completion = 0;
        }

        std::uint32_t deadline_event =
            cuda_earliest_deadline(remaining, deadline, n);
        if (deadline_event <= time) {
            for (std::uint32_t i = 0; i < n; ++i) {
                if (remaining[i] != 0 && deadline[i] <= time) {
                    ++total_misses;
                    if (running == i) {
                        running = INVALID_TASK;
                        running_completion = 0;
                    }
                    remaining[i] = 0;
                }
            }
        }

        for (std::uint32_t i = 0; i < n; ++i) {
            while (next_release[i] <= time &&
                   next_release[i] < horizon) {
                ++total_jobs;
                std::uint32_t actual = C[i];
                if (mode == 1) {
                    // Counter-based RNG has a deterministic key for set/trial/
                    // task/job. Philox supplies an independent GPU RNG stream.
                    // Only the counter-based path matches the CPU bit for bit.
                    // Philox draws in call order from a per-trial stream, so
                    // it is checked statistically instead: equivalent within
                    // the margin in results/phase10_rng_equivalence.csv.
                    const double u = rng_mode == 1
                        ? curand_uniform_double(&philox)
                        : rng_uniform(
                              seed, set_id, trial_id, i, job_id[i], 4, 0);
                    actual = cuda_actual_time(
                        quantiles, u, C[i]);
                }
                if (remaining[i] == 0) {
                    remaining[i] = actual;
                    deadline[i] = next_release[i] + D[i];
                }
                ++job_id[i];
                if (next_release[i] <= UINT32_MAX - T[i]) {
                    next_release[i] += T[i];
                } else {
                    next_release[i] = horizon;
                }
            }
        }

        running = cuda_highest_ready(remaining, n);
        if (running != INVALID_TASK) {
            running_completion = time + remaining[running];
        } else {
            running_completion = 0;
        }

        if (time >= horizon) {
            break;
        }
        // Jump directly to the next release, completion, or deadline instead
        // of iterating every clock tick. This is a discrete-event simulation.

        std::uint32_t next = horizon;
        for (std::uint32_t i = 0; i < n; ++i) {
            if (next_release[i] < next) {
                next = next_release[i];
            }
        }
        if (running != INVALID_TASK &&
            running_completion < next) {
            next = running_completion;
        }
        std::uint32_t deadline_event2 =
            cuda_earliest_deadline(remaining, deadline, n);
        if (deadline_event2 < next) {
            next = deadline_event2;
        }
        if (next <= time) {
            break;
        }
        time = next;
    }
}

// Thread-per-trial simulator kernel.
// Owns: one thread owns one (set, trial) pair and runs the whole event loop
//   for it. The `trials` consecutive ids starting at k*trials all simulate
//   the k-th set in sorted (binned) order.
// Reads/writes: reads its set's C, T, D (set-major), n, the permutation and
//   the shared quantile table; writes one jobs/misses/events word for its
//   trial at set*trials + trial.
// Divergence: every thread runs its own data-dependent event loop. Trials of
//   one set see different random job times, so they take different branches
//   (preempt or not, miss or not) and can need different event counts; the
//   warp runs until its longest trial ends. The event-count proxy in
//   REPORT.md estimates only 0.094% wasted lane work here, likely because
//   periodic releases fix most events. Branch-level divergence inside each
//   event is not measured (Nsight Compute counters are blocked).
// Memory: with 64 trials, a warp's 32 threads all belong to one set, so they
//   read the same C/T/D words (a broadcast). The output writes are
//   coalesced because consecutive threads write consecutive trial slots.
//   Local-memory arrays are indexed differently per thread, so those
//   accesses are likely not coalesced (inferred, not profiled).
__global__ void simulator_thread_trial_kernel(
    const std::uint32_t* C,
    const std::uint32_t* T,
    const std::uint32_t* D,
    const std::uint32_t* n,
    const std::uint32_t* permutation,
    std::uint32_t num_sets,
    std::uint32_t trials,
    std::uint64_t seed,
    std::uint32_t mode,
    std::uint32_t rng_mode,
    std::uint32_t horizon_factor,
    const double* quantiles,
    std::uint32_t* trial_jobs,
    std::uint32_t* trial_misses,
    std::uint32_t* trial_events) {
    // Thread-per-trial: a global thread id maps to exactly one (set, trial).
    // Example with 64 trials: id 200 -> sorted_set 3, trial 8.
    std::uint32_t id =
        blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t count = num_sets * trials;
    if (id >= count) {
        return;
    }
    const std::uint32_t sorted_set = id / trials;
    const std::uint32_t trial = id - sorted_set * trials;
    const std::uint32_t set = permutation[sorted_set];
    std::uint32_t max_period = 1;
    for (std::uint32_t i = 0; i < n[set]; ++i) {
        std::uint32_t index = set * MAX_TASKS + i;
        if (T[index] > max_period) {
            max_period = T[index];
        }
    }
    std::uint64_t horizon64 =
        static_cast<std::uint64_t>(horizon_factor) * max_period;
    std::uint32_t horizon =
        horizon64 > UINT32_MAX
            ? UINT32_MAX : static_cast<std::uint32_t>(horizon64);
    std::uint32_t jobs = 0, misses = 0, events = 0;
    simulate_cuda_trial(
        C + set * MAX_TASKS,
        T + set * MAX_TASKS,
        D + set * MAX_TASKS,
        n[set], set, trial, seed, mode, rng_mode, trials,
        horizon, quantiles,
        jobs, misses, events);
    const std::uint32_t trial_id = set * trials + trial;
    trial_jobs[trial_id] = jobs;
    trial_misses[trial_id] = misses;
    trial_events[trial_id] = events;
}

// Warp-per-set simulator kernel.
// Owns: one warp owns one set. Lane l runs trials l, l+32, l+64, ... of that
//   set. Example with 64 trials: lane 5 runs trials 5 and 37. With fewer
//   than 32 trials, lanes >= trials have no work at all.
// Reads/writes: same inputs as thread-per-trial; each lane writes its trials'
//   outputs at set*trials + trial.
// Divergence: the same per-trial event-loop divergence as thread-per-trial.
//   Each lane also runs its trials one after another, so the warp is busy
//   until the lane whose trials add up to the most events is done. REPORT.md's event-count proxy
//   is 0.070% wasted lane work for this mapping; hardware values are not
//   measured.
// Memory: all 32 lanes read the same set's C/T/D (broadcast). On each pass
//   of the trial loop, lanes write 32 consecutive trial slots (coalesced).
__global__ void simulator_warp_set_kernel(
    const std::uint32_t* C,
    const std::uint32_t* T,
    const std::uint32_t* D,
    const std::uint32_t* n,
    const std::uint32_t* permutation,
    std::uint32_t num_sets,
    std::uint32_t trials,
    std::uint64_t seed,
    std::uint32_t mode,
    std::uint32_t rng_mode,
    std::uint32_t horizon_factor,
    const double* quantiles,
    std::uint32_t* trial_jobs,
    std::uint32_t* trial_misses,
    std::uint32_t* trial_events) {
    // Warp-per-set: a 32-lane warp owns one set. Each lane handles a strided
    // subset of that set's trials.
    std::uint32_t id =
        blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t warp = id / 32;
    std::uint32_t lane = id & 31;
    if (warp >= num_sets) {
        return;
    }
    std::uint32_t set =
        permutation != nullptr ? permutation[warp] : warp;
    std::uint32_t max_period = 1;
    for (std::uint32_t i = 0; i < n[set]; ++i) {
        std::uint32_t index = set * MAX_TASKS + i;
        if (T[index] > max_period) {
            max_period = T[index];
        }
    }
    std::uint64_t horizon64 =
        static_cast<std::uint64_t>(horizon_factor) * max_period;
    std::uint32_t horizon =
        horizon64 > UINT32_MAX
            ? UINT32_MAX : static_cast<std::uint32_t>(horizon64);
    for (std::uint32_t trial = lane; trial < trials; trial += 32) {
        std::uint32_t jobs = 0, misses = 0, events = 0;
        simulate_cuda_trial(
            C + set * MAX_TASKS,
            T + set * MAX_TASKS,
            D + set * MAX_TASKS,
            n[set], set, trial, seed, mode, rng_mode, trials,
            horizon, quantiles,
            jobs, misses, events);
        std::uint32_t trial_id = set * trials + trial;
        trial_jobs[trial_id] = jobs;
        trial_misses[trial_id] = misses;
        trial_events[trial_id] = events;
    }
}

}  // namespace

SimulatorCudaOutput simulate_batch_cuda(
    const Batch& batch,
    const SimulationConfig& config,
    const QuantileTable& table,
    SimulatorCudaMapping mapping,
    SimulatorCudaBinning binning,
    std::uint32_t block_size,
    SimulatorCudaRng rng,
    SimulatorCudaReduction reduction) {
    SimulatorCudaOutput output;
    if (batch.num_sets == 0) {
        return output;
    }
    if (block_size == 0 ||
        (mapping == SimulatorCudaMapping::WarpPerSet &&
         block_size % 32 != 0)) {
        std::fprintf(stderr,
                     "invalid CUDA simulator block size: %u\n", block_size);
        std::exit(1);
    }
    SetMajorSoA layout = to_set_major(batch);
    // Set-major layout is intentional here: set * MAX_TASKS + task points to
    // a task's C/T/D values, while trial arrays are set * trials + trial.
    const std::size_t set_elements =
        static_cast<std::size_t>(batch.num_sets) * MAX_TASKS;
    const std::size_t trial_elements =
        static_cast<std::size_t>(batch.num_sets) * config.trials;

    std::uint32_t *d_C, *d_T, *d_D, *d_n, *d_perm,
                  *d_trial_jobs, *d_trial_misses, *d_trial_events,
                  *d_set_jobs, *d_set_misses, *d_set_trials_miss,
                  *d_set_max_events;
    double* d_quantiles;
    CUDA_SIM_CHECK(cudaMalloc(&d_C, set_elements * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_T, set_elements * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_D, set_elements * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_n,
                              batch.num_sets * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_perm,
                              batch.num_sets * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_trial_jobs,
                              trial_elements * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_trial_misses,
                              trial_elements * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_trial_events,
                              trial_elements * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_set_jobs,
                              batch.num_sets * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_set_misses,
                              batch.num_sets * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_set_trials_miss,
                              batch.num_sets * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_set_max_events,
                              batch.num_sets * sizeof(std::uint32_t)));
    CUDA_SIM_CHECK(cudaMalloc(&d_quantiles,
                              QUANTILE_COUNT * sizeof(double)));
    // CUB temporary storage is sized and allocated outside the timed region.
    const std::size_t reduce_temp_bytes = trial_reduction_temp_bytes(
        reduction, batch.num_sets, config.trials);
    void* d_reduce_temp = nullptr;
    if (reduce_temp_bytes != 0) {
        CUDA_SIM_CHECK(cudaMalloc(&d_reduce_temp, reduce_temp_bytes));
    }

    std::vector<std::uint32_t> permutation(batch.num_sets);
    for (std::uint32_t i = 0; i < batch.num_sets; ++i) {
        permutation[i] = i;
    }
    if (binning != SimulatorCudaBinning::None) {
        // Optional binning sorts sets by estimated event count before launch.
        // The permutation lets neighboring warps tend to have similar work.
        // EventEstimate key: total releases in the horizon, sum of
        // ceil(horizon / T), known without simulating. The other key runs
        // trial 0 of every set on the CPU first, which is exact for that
        // trial but costs CPU time. REPORT.md notes binning reorders the same
        // work and left the proxy values unchanged in the 64-trial workload.
        // This path sorts on the CPU with std::sort; the RTA warp kernel in
        // rta_phase5.cu sorts on the GPU with Thrust.
        std::vector<std::uint32_t> key(batch.num_sets);
        for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
            std::uint32_t max_period = 1;
            for (const Task& task : batch.sets[s].tasks) {
                max_period = std::max(max_period, task.T);
            }
            if (binning == SimulatorCudaBinning::EventEstimate) {
                const std::uint64_t horizon64 =
                    static_cast<std::uint64_t>(config.horizon_factor) *
                    max_period;
                const std::uint32_t horizon =
                    horizon64 > UINT32_MAX
                        ? UINT32_MAX
                        : static_cast<std::uint32_t>(horizon64);
                std::uint32_t estimate = 0;
                for (const Task& task : batch.sets[s].tasks) {
                    estimate +=
                        (horizon + task.T - 1) / task.T;
                }
                key[s] = estimate;
            } else {
                const std::uint64_t horizon64 =
                    static_cast<std::uint64_t>(config.horizon_factor) *
                    max_period;
                const std::uint32_t horizon =
                    horizon64 > UINT32_MAX
                        ? UINT32_MAX
                        : static_cast<std::uint32_t>(horizon64);
                key[s] = simulate_trial(
                    batch.sets[s], s, 0, config, table, horizon).event_count;
            }
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
        pairs.reserve(batch.num_sets);
        for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
            pairs.push_back({key[s], s});
        }
        std::sort(pairs.begin(), pairs.end());
        for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
            permutation[s] = pairs[s].second;
        }
    }

    cudaEvent_t h2d_start, h2d_stop, kernel_start, kernel_stop,
                reduce_start, d2h_start, d2h_stop;
    CUDA_SIM_CHECK(cudaEventCreate(&h2d_start));
    CUDA_SIM_CHECK(cudaEventCreate(&h2d_stop));
    CUDA_SIM_CHECK(cudaEventCreate(&kernel_start));
    CUDA_SIM_CHECK(cudaEventCreate(&kernel_stop));
    CUDA_SIM_CHECK(cudaEventCreate(&reduce_start));
    CUDA_SIM_CHECK(cudaEventCreate(&d2h_start));
    CUDA_SIM_CHECK(cudaEventCreate(&d2h_stop));

    CUDA_SIM_CHECK(cudaEventRecord(h2d_start));
    // Copy task parameters, set counts, binning permutation, and quantile table.
    CUDA_SIM_CHECK(cudaMemcpy(d_C, layout.C.data(),
                              set_elements * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice));
    CUDA_SIM_CHECK(cudaMemcpy(d_T, layout.T.data(),
                              set_elements * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice));
    CUDA_SIM_CHECK(cudaMemcpy(d_D, layout.D.data(),
                              set_elements * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice));
    CUDA_SIM_CHECK(cudaMemcpy(d_n, layout.n.data(),
                              batch.num_sets * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice));
    CUDA_SIM_CHECK(cudaMemcpy(d_perm, permutation.data(),
                              batch.num_sets * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice));
    CUDA_SIM_CHECK(cudaMemcpy(d_quantiles, table.fraction.data(),
                              QUANTILE_COUNT * sizeof(double),
                              cudaMemcpyHostToDevice));
    CUDA_SIM_CHECK(cudaEventRecord(h2d_stop));
    CUDA_SIM_CHECK(cudaEventSynchronize(h2d_stop));

    CUDA_SIM_CHECK(cudaEventRecord(kernel_start));
    if (mapping == SimulatorCudaMapping::ThreadPerTrial) {
        // One thread per trial means many independent threads execute the
        // complete discrete-event function for separate trials.
        std::uint32_t threads = block_size;
        std::uint32_t blocks =
            (static_cast<std::uint32_t>(trial_elements) + threads - 1) /
            threads;
        simulator_thread_trial_kernel<<<blocks, threads>>>(
            d_C, d_T, d_D, d_n, d_perm,
            batch.num_sets, config.trials, config.seed,
            config.mode == ExecutionMode::WCET ? 0 : 1,
            rng == SimulatorCudaRng::CounterBased ? 0 : 1,
            config.horizon_factor, d_quantiles,
            d_trial_jobs, d_trial_misses, d_trial_events);
    } else {
        std::uint32_t threads = block_size;
        std::uint32_t warpsPerBlock = threads / 32;
        std::uint32_t blocks =
            (batch.num_sets + warpsPerBlock - 1) / warpsPerBlock;
        simulator_warp_set_kernel<<<blocks, threads>>>(
            d_C, d_T, d_D, d_n, d_perm,
            batch.num_sets, config.trials, config.seed,
            config.mode == ExecutionMode::WCET ? 0 : 1,
            rng == SimulatorCudaRng::CounterBased ? 0 : 1,
            config.horizon_factor, d_quantiles,
            d_trial_jobs, d_trial_misses, d_trial_events);
    }
    CUDA_SIM_CHECK(cudaGetLastError());
    // The simulation kernels leave one row per trial. The reduction turns
    // the trials of each set into four per-set totals (see
    // trial_reduction.cu). kernel_ms covers simulation plus reduction;
    // reduce_ms is the reduction share alone.
    CUDA_SIM_CHECK(cudaEventRecord(reduce_start));
    TrialReductionBuffers reduce_buffers;
    reduce_buffers.trial_jobs = d_trial_jobs;
    reduce_buffers.trial_misses = d_trial_misses;
    reduce_buffers.trial_events = d_trial_events;
    reduce_buffers.set_jobs = d_set_jobs;
    reduce_buffers.set_misses = d_set_misses;
    reduce_buffers.set_trials_with_miss = d_set_trials_miss;
    reduce_buffers.set_max_events = d_set_max_events;
    launch_trial_reduction(reduction, reduce_buffers,
                           batch.num_sets, config.trials,
                           d_reduce_temp, reduce_temp_bytes);
    CUDA_SIM_CHECK(cudaEventRecord(kernel_stop));
    CUDA_SIM_CHECK(cudaEventSynchronize(kernel_stop));

    std::vector<std::uint32_t> set_jobs(batch.num_sets);
    std::vector<std::uint32_t> set_misses(batch.num_sets);
    std::vector<std::uint32_t> set_trials_miss(batch.num_sets);
    std::vector<std::uint32_t> set_max_events(batch.num_sets);
    output.event_counts.resize(trial_elements);
    CUDA_SIM_CHECK(cudaEventRecord(d2h_start));
    CUDA_SIM_CHECK(cudaMemcpy(set_jobs.data(), d_set_jobs,
                              batch.num_sets * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
    CUDA_SIM_CHECK(cudaMemcpy(set_misses.data(), d_set_misses,
                              batch.num_sets * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
    CUDA_SIM_CHECK(cudaMemcpy(set_trials_miss.data(), d_set_trials_miss,
                              batch.num_sets * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
    CUDA_SIM_CHECK(cudaMemcpy(set_max_events.data(), d_set_max_events,
                              batch.num_sets * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
    CUDA_SIM_CHECK(cudaMemcpy(output.event_counts.data(), d_trial_events,
                              trial_elements * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
    CUDA_SIM_CHECK(cudaEventRecord(d2h_stop));
    CUDA_SIM_CHECK(cudaEventSynchronize(d2h_stop));

    float h2d = 0.0f, kernel = 0.0f, reduce = 0.0f, d2h = 0.0f;
    CUDA_SIM_CHECK(cudaEventElapsedTime(&h2d, h2d_start, h2d_stop));
    CUDA_SIM_CHECK(cudaEventElapsedTime(&kernel, kernel_start, kernel_stop));
    CUDA_SIM_CHECK(cudaEventElapsedTime(&reduce, reduce_start, kernel_stop));
    CUDA_SIM_CHECK(cudaEventElapsedTime(&d2h, d2h_start, d2h_stop));
    output.h2d_ms = h2d;
    output.kernel_ms = kernel;
    output.reduce_ms = reduce;
    output.d2h_ms = d2h;
    output.sets.resize(batch.num_sets);
    output.set_order = std::move(permutation);
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        SetSimulationResult& set = output.sets[s];
        set.total_jobs = set_jobs[s];
        set.total_misses = set_misses[s];
        set.trials_with_miss = set_trials_miss[s];
        set.max_event_count = set_max_events[s];
    }

    cudaFree(d_C);
    cudaFree(d_T);
    cudaFree(d_D);
    cudaFree(d_n);
    cudaFree(d_perm);
    cudaFree(d_trial_jobs);
    cudaFree(d_trial_misses);
    cudaFree(d_trial_events);
    cudaFree(d_set_jobs);
    cudaFree(d_set_misses);
    cudaFree(d_set_trials_miss);
    cudaFree(d_set_max_events);
    cudaFree(d_quantiles);
    cudaFree(d_reduce_temp);
    cudaEventDestroy(h2d_start);
    cudaEventDestroy(h2d_stop);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaEventDestroy(reduce_start);
    cudaEventDestroy(d2h_start);
    cudaEventDestroy(d2h_stop);
    return output;
}

KernelStaticInfo simulator_thread_trial_kernel_info(int block_size) {
    return query_kernel_info("simulator_thread_trial_kernel",
                             simulator_thread_trial_kernel, block_size);
}

KernelStaticInfo simulator_warp_set_kernel_info(int block_size) {
    return query_kernel_info("simulator_warp_set_kernel",
                             simulator_warp_set_kernel, block_size);
}

}  // namespace gpu_rta
