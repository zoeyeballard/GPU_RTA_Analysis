#include "generator.hpp"
#include "rta_openmp.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

}  // namespace

int main(int argc, char** argv) {
    try {
        std::uint32_t num_sets = 1000000;
        std::uint32_t n_tasks = 16;
        std::uint32_t repeats = 5;
        double utilization = 0.8;
        std::string output_path = "results/phase10_openmp_profile.csv";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--sets" && i + 1 < argc) {
                num_sets = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--tasks" && i + 1 < argc) {
                n_tasks = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--repeats" && i + 1 < argc) {
                repeats = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--utilization" && i + 1 < argc) {
                utilization = std::stod(argv[++i]);
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else {
                throw std::invalid_argument("unknown or incomplete argument: " +
                                            arg);
            }
        }
        if (num_sets == 0 || n_tasks == 0 || n_tasks > gpu_rta::MAX_TASKS ||
            repeats == 0) {
            throw std::invalid_argument("invalid OpenMP profile config");
        }

        gpu_rta::GeneratorConfig config;
        config.seed = UINT64_C(7640891576956012809);
        config.num_sets = num_sets;
        config.num_tasks = n_tasks;
        config.target_utilization = utilization;
        const auto generation_start = Clock::now();
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        const double generation_ms =
            std::chrono::duration<double, std::milli>(
                Clock::now() - generation_start).count();

        const std::uint32_t threads =
            static_cast<std::uint32_t>(omp_get_max_threads());
        omp_set_num_threads(static_cast<int>(threads));
        std::vector<double> times;
        times.reserve(repeats);
        for (std::uint32_t run = 0; run < repeats; ++run) {
            const auto start = Clock::now();
            const auto result = gpu_rta::rta_batch_openmp(
                batch, gpu_rta::OpenMpSchedule::Static);
            times.push_back(
                std::chrono::duration<double, std::milli>(
                    Clock::now() - start).count());
            if (result.size() != batch.num_sets) {
                throw std::runtime_error(
                    "OpenMP RTA returned an unexpected result count");
            }
        }
        std::sort(times.begin(), times.end());
        const double median_ms = times[times.size() / 2];
        std::ofstream output(output_path);
        if (!output) {
            throw std::runtime_error("unable to open output: " + output_path);
        }
        output << "implementation,n_tasks,utilization,num_sets,threads,"
                  "repeats,generation_ms,compute_ms,end_to_end_ms,"
                  "compute_sets_per_sec,end_to_end_sets_per_sec\n"
               << "openmp-static," << n_tasks << ','
               << std::fixed << std::setprecision(6) << utilization << ','
               << num_sets << ',' << threads << ',' << repeats << ','
               << generation_ms << ',' << median_ms << ','
               << generation_ms + median_ms << ','
               << num_sets * 1000.0 / median_ms << ','
               << num_sets * 1000.0 / (generation_ms + median_ms) << '\n';
        std::cout << "Wrote " << output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "OpenMP profile workload failed: "
                  << error.what() << '\n';
        return 1;
    }
}
