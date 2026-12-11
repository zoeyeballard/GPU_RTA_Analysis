// Isolated timing of the per-set trial reduction: CUB segmented reduce vs the
// original custom kernel, on identical device buffers. In the full simulator
// benchmark the reduction is a tiny fraction of an ~8 s run, so its timing
// there is a single noisy sample; this harness repeats each reduction and
// reports the median. Inputs are seeded synthetic per-trial values (the
// reduction's cost does not depend on the simulated schedule); every timed
// output is checked against a host reference.
#include "trial_reduction.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(error));               \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

struct HostSets {
    std::vector<std::uint32_t> jobs, misses, trials_with_miss, max_events;
};

double median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return n % 2 ? values[n / 2]
                 : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

}  // namespace

int main(int argc, char** argv) {
    std::string output_path = "results/phase10_sim_reduction_bench.csv";
    int repeats = 25;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (arg == "--repeats" && i + 1 < argc) {
            repeats = std::stoi(argv[++i]);
        } else {
            std::cerr << "unknown or incomplete argument: " << arg << '\n';
            return 1;
        }
    }
    std::ofstream out(output_path);
    if (!out || repeats < 1) {
        std::cerr << "cannot write " << output_path << '\n';
        return 1;
    }
    out << "num_sets,trials,reduction,temp_bytes,repeats,median_ms,min_ms,"
           "max_ms,input_gb_per_sec,parity\n";

    const std::uint32_t set_counts[] = {10000, 100000, 1000000};
    const std::uint32_t trial_counts[] = {4, 64};
    using gpu_rta::SimulatorCudaReduction;
    const SimulatorCudaReduction reductions[] = {
        SimulatorCudaReduction::CustomKernel, SimulatorCudaReduction::Cub};

    for (std::uint32_t trials : trial_counts) {
        for (std::uint32_t num_sets : set_counts) {
            const std::size_t elements =
                static_cast<std::size_t>(num_sets) * trials;
            std::mt19937 rng(0x5eed0000u + num_sets + trials);
            std::uniform_int_distribution<std::uint32_t> jobs_d(500, 6000);
            std::uniform_int_distribution<std::uint32_t> events_d(1000, 9000);
            std::uniform_int_distribution<std::uint32_t> miss_d(0, 99);
            std::vector<std::uint32_t> jobs(elements), misses(elements),
                events(elements);
            for (std::size_t i = 0; i < elements; ++i) {
                jobs[i] = jobs_d(rng);
                events[i] = events_d(rng);
                const std::uint32_t m = miss_d(rng);
                misses[i] = m < 95 ? 0 : m - 94;  // ~5% trials with misses
            }
            HostSets expected;
            expected.jobs.assign(num_sets, 0);
            expected.misses.assign(num_sets, 0);
            expected.trials_with_miss.assign(num_sets, 0);
            expected.max_events.assign(num_sets, 0);
            for (std::uint32_t s = 0; s < num_sets; ++s) {
                for (std::uint32_t t = 0; t < trials; ++t) {
                    const std::size_t i =
                        static_cast<std::size_t>(s) * trials + t;
                    expected.jobs[s] += jobs[i];
                    expected.misses[s] += misses[i];
                    expected.trials_with_miss[s] += misses[i] != 0;
                    expected.max_events[s] =
                        std::max(expected.max_events[s], events[i]);
                }
            }

            std::uint32_t* d[7];
            for (int k = 0; k < 3; ++k) {
                CHECK(cudaMalloc(&d[k], elements * sizeof(std::uint32_t)));
            }
            for (int k = 3; k < 7; ++k) {
                CHECK(cudaMalloc(&d[k], num_sets * sizeof(std::uint32_t)));
            }
            CHECK(cudaMemcpy(d[0], jobs.data(), elements * 4,
                             cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(d[1], misses.data(), elements * 4,
                             cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(d[2], events.data(), elements * 4,
                             cudaMemcpyHostToDevice));
            gpu_rta::TrialReductionBuffers buffers;
            buffers.trial_jobs = d[0];
            buffers.trial_misses = d[1];
            buffers.trial_events = d[2];
            buffers.set_jobs = d[3];
            buffers.set_misses = d[4];
            buffers.set_trials_with_miss = d[5];
            buffers.set_max_events = d[6];

            cudaEvent_t start, stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));
            for (SimulatorCudaReduction reduction : reductions) {
                const std::size_t temp_bytes =
                    gpu_rta::trial_reduction_temp_bytes(
                        reduction, num_sets, trials);
                void* d_temp = nullptr;
                if (temp_bytes) CHECK(cudaMalloc(&d_temp, temp_bytes));
                for (int k = 3; k < 7; ++k) {
                    CHECK(cudaMemset(d[k], 0xff,
                                     num_sets * sizeof(std::uint32_t)));
                }
                for (int w = 0; w < 3; ++w) {
                    gpu_rta::launch_trial_reduction(
                        reduction, buffers, num_sets, trials, d_temp,
                        temp_bytes);
                }
                std::vector<float> times;
                for (int r = 0; r < repeats; ++r) {
                    CHECK(cudaEventRecord(start));
                    gpu_rta::launch_trial_reduction(
                        reduction, buffers, num_sets, trials, d_temp,
                        temp_bytes);
                    CHECK(cudaEventRecord(stop));
                    CHECK(cudaEventSynchronize(stop));
                    float ms = 0.0f;
                    CHECK(cudaEventElapsedTime(&ms, start, stop));
                    times.push_back(ms);
                }
                HostSets got;
                std::vector<std::uint32_t>* fields[4] = {
                    &got.jobs, &got.misses, &got.trials_with_miss,
                    &got.max_events};
                for (int k = 0; k < 4; ++k) {
                    fields[k]->resize(num_sets);
                    CHECK(cudaMemcpy(fields[k]->data(), d[3 + k],
                                     num_sets * 4, cudaMemcpyDeviceToHost));
                }
                const bool parity =
                    got.jobs == expected.jobs &&
                    got.misses == expected.misses &&
                    got.trials_with_miss == expected.trials_with_miss &&
                    got.max_events == expected.max_events;
                const double med = median(times);
                const double input_gb =
                    3.0 * elements * sizeof(std::uint32_t) / 1.0e9;
                out << num_sets << ',' << trials << ','
                    << gpu_rta::reduction_name(reduction) << ','
                    << temp_bytes << ',' << repeats << ','
                    << std::fixed << std::setprecision(6) << med << ','
                    << *std::min_element(times.begin(), times.end()) << ','
                    << *std::max_element(times.begin(), times.end()) << ','
                    << std::setprecision(3) << input_gb / (med / 1000.0)
                    << ',' << (parity ? "PASS" : "FAIL") << '\n';
                std::cout << num_sets << " sets x " << trials << " trials "
                          << gpu_rta::reduction_name(reduction)
                          << ": median " << std::setprecision(6) << med
                          << " ms, parity " << (parity ? "PASS" : "FAIL")
                          << '\n';
                cudaFree(d_temp);
                if (!parity) {
                    std::cerr << "reduction parity failure\n";
                    return 1;
                }
            }
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            for (std::uint32_t* p : d) cudaFree(p);
        }
    }
    std::cout << "Wrote " << output_path << '\n';
    return 0;
}
