#pragma once

#include <cstdint>

// When nvcc compiles this header, every function below is marked
// __host__ __device__, so the CPU code and the GPU kernels compile the very
// same source. A plain C++ compiler sees the macro as empty.
#ifdef __CUDACC__
#define GPU_RTA_HD __host__ __device__
#else
#define GPU_RTA_HD
#endif

namespace gpu_rta {

// The SplitMix64 finalizer: shifts, xors and multiplies that scramble all 64
// bits, so inputs that differ in one bit give unrelated outputs. It uses
// only integer operations, which give exactly the same result on CPU and GPU.
GPU_RTA_HD inline std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

// Counter-based RNG: every identity field is hashed into a repeatable key.
// Why: there is no generator object that threads would have to share or
// advance in order. Any thread, on CPU or GPU, in any order, can compute
// "the random number for task 3, job 7 of trial 12 of set 5" directly.
//   seed     - the experiment seed; change it to get a new experiment.
//   set_id   - which task set.
//   trial_id - which Monte Carlo trial of that set (0 in the generator).
//   task_id  - which task inside the set.
//   job_id   - which job (release) of that task (0 in the generator).
//   purpose  - what the number is for (period, utilization, deadline, job
//              time), so two uses of the same identity get unrelated values.
// Each field is xored in with its own odd constant and then mixed, so
// swapping two fields (set 1 task 2 vs set 2 task 1) gives different keys.
GPU_RTA_HD inline std::uint64_t rng_key(std::uint64_t seed,
                                         std::uint32_t set_id,
                                         std::uint32_t trial_id,
                                         std::uint32_t task_id,
                                         std::uint32_t job_id,
                                         std::uint32_t purpose) {
    std::uint64_t x = seed;
    x ^= (static_cast<std::uint64_t>(set_id) + UINT64_C(0x9e3779b97f4a7c15));
    x = mix64(x);
    x ^= (static_cast<std::uint64_t>(trial_id) + UINT64_C(0x3c6ef372fe94f82b));
    x = mix64(x);
    x ^= (static_cast<std::uint64_t>(task_id) + UINT64_C(0xa4093822299f31d0));
    x = mix64(x);
    x ^= (static_cast<std::uint64_t>(job_id) + UINT64_C(0x82e2b7ccdd75ec49));
    x = mix64(x);
    x ^= (static_cast<std::uint64_t>(purpose) + UINT64_C(0x27d4eb2f165667c5));
    return mix64(x);
}

GPU_RTA_HD inline std::uint64_t rng_next(std::uint64_t& state) {
    state += UINT64_C(0x9e3779b97f4a7c15);
    return mix64(state);
}

// The counter lets one identity draw several numbers (counter 0, 1, 2, ...).
// Every caller in src/ currently passes 0.
GPU_RTA_HD inline std::uint64_t rng_from_key(std::uint64_t key,
                                              std::uint64_t counter) {
    std::uint64_t state = key ^ (counter * UINT64_C(0x9e3779b97f4a7c15));
    return rng_next(state);
}

GPU_RTA_HD inline std::uint32_t rng_u32(std::uint64_t seed,
                                         std::uint32_t set_id,
                                         std::uint32_t trial_id,
                                         std::uint32_t task_id,
                                         std::uint32_t job_id,
                                         std::uint32_t purpose,
                                         std::uint64_t counter) {
    return static_cast<std::uint32_t>(
        rng_from_key(rng_key(seed, set_id, trial_id, task_id, job_id, purpose),
                     counter));
}

GPU_RTA_HD inline double rng_uniform(std::uint64_t seed,
                                      std::uint32_t set_id,
                                      std::uint32_t trial_id,
                                      std::uint32_t task_id,
                                      std::uint32_t job_id,
                                      std::uint32_t purpose,
                                      std::uint64_t counter) {
    const std::uint64_t x =
        rng_from_key(rng_key(seed, set_id, trial_id, task_id, job_id, purpose),
                     counter);
    // Keep the top 53 bits (a double's mantissa width) and multiply by 2^-53
    // to land in [0, 1). Both steps are exact in IEEE double, so the CPU and
    // GPU produce bit-identical uniforms from the same integer.
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

}  // namespace gpu_rta
