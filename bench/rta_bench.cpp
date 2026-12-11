#include "generator.hpp"
#include "rta_openmp.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

namespace {

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

double average_iterations(
    const std::vector<gpu_rta::RtaSetResult>& results) {
    std::uint64_t sum = 0;
    for (const gpu_rta::RtaSetResult& result : results) {
        sum += result.total_iterations;
    }
    return static_cast<double>(sum) /
           static_cast<double>(results.size());
}

void warm_up(const gpu_rta::Batch& batch) {
    volatile std::uint64_t sink = 0;
    std::vector<gpu_rta::RtaSetResult> results =
        gpu_rta::rta_batch_openmp(batch, gpu_rta::OpenMpSchedule::Static);
    for (const gpu_rta::RtaSetResult& result : results) {
        sink += result.total_iterations;
    }
    (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
    std::uint32_t num_sets = 100000;
    std::uint32_t num_tasks = 16;
    double utilization = 0.8;
    std::string output = "results/rta_bench.csv";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sets" && i + 1 < argc) {
            num_sets = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--tasks" && i + 1 < argc) {
            num_tasks = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--utilization" && i + 1 < argc) {
            utilization = std::stod(argv[++i]);
        } else if (arg == "--output" && i + 1 < argc) {
            output = argv[++i];
        }
    }

    gpu_rta::GeneratorConfig config;
    config.num_sets = num_sets;
    config.num_tasks = num_tasks;
    config.target_utilization = utilization;

    std::vector<double> generation_times;
    gpu_rta::Batch batch;
    for (int run = 0; run < 5; ++run) {
        const Clock::time_point start = Clock::now();
        batch = gpu_rta::generate_batch(config);
        generation_times.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    const double generation_time = median(generation_times);

    const int max_threads = omp_get_max_threads();
    std::vector<int> thread_counts;
    for (int threads = 1; threads <= max_threads; threads *= 2) {
        thread_counts.push_back(threads);
    }
    if (thread_counts.back() != max_threads) {
        thread_counts.push_back(max_threads);
    }

    std::ofstream bench(output);
    bench << "impl,layout,n_tasks,utilization,num_sets,threads,time_ms,"
             "sets_per_sec,avg_iters_per_set\n";
    std::ofstream generation("results/rta_generation.csv");
    generation << "num_sets,n_tasks,utilization,generation_time_ms\n";
    generation << num_sets << ',' << num_tasks << ',' << std::fixed
               << std::setprecision(6) << utilization << ','
               << generation_time << '\n';

    warm_up(batch);

    omp_set_num_threads(1);
    std::vector<double> serial_times;
    std::vector<gpu_rta::RtaSetResult> serial_last;
    for (int run = 0; run < 5; ++run) {
        const Clock::time_point start = Clock::now();
        serial_last = gpu_rta::rta_batch(batch);
        serial_times.push_back(
            std::chrono::duration<double, std::milli>(
                Clock::now() - start).count());
    }
    const double serial_time_ms = median(serial_times);
    const double serial_avg = average_iterations(serial_last);
    bench << "serial,set-major," << num_tasks << ',' << std::fixed
          << std::setprecision(6) << utilization << ',' << num_sets
          << ",1," << serial_time_ms << ','
          << num_sets * 1000.0 / serial_time_ms << ','
          << serial_avg << '\n';

    for (int threads : thread_counts) {
        omp_set_num_threads(threads);

        for (gpu_rta::OpenMpSchedule schedule :
             {gpu_rta::OpenMpSchedule::Static,
              gpu_rta::OpenMpSchedule::Dynamic}) {
            std::vector<double> times;
            std::vector<gpu_rta::RtaSetResult> last;
            for (int run = 0; run < 5; ++run) {
                const Clock::time_point start = Clock::now();
                last = gpu_rta::rta_batch_openmp(batch, schedule);
                times.push_back(
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - start).count());
            }
            const double time_ms = median(times);
            const double avg = average_iterations(last);
            const char* schedule_name =
                schedule == gpu_rta::OpenMpSchedule::Static
                    ? "openmp-static" : "openmp-dynamic";
            bench << schedule_name << ",set-major," << num_tasks << ','
                  << std::fixed << std::setprecision(6) << utilization << ','
                  << num_sets << ',' << threads << ',' << time_ms << ','
                  << num_sets * 1000.0 / time_ms << ',' << avg << '\n';
        }
    }

    bench.close();
    generation.close();
    std::cout << "Wrote " << output << " and results/rta_generation.csv\n";
    std::cout << "Generation median_ms=" << generation_time
              << " max_threads=" << max_threads << "\n";
    return 0;
}
