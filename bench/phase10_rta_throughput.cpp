#include "generator.hpp"
#include "rta.hpp"
#include "rta_cuda.hpp"
#include "rta_opencl.hpp"
#include "rta_openmp.hpp"
#include "rng.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Measurement {
    std::string implementation;
    std::uint32_t threads = 0;
    double compute_ms = 0.0;
    double host_pipeline_ms = 0.0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    std::uint64_t checksum = UINT64_C(1469598103934665603);
};

std::vector<std::uint32_t> parse_sizes(const std::string& value) {
    std::vector<std::uint32_t> sizes;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        const unsigned long long parsed = std::stoull(item);
        if (parsed == 0 || parsed > UINT32_MAX) {
            throw std::invalid_argument("set counts must fit uint32_t");
        }
        sizes.push_back(static_cast<std::uint32_t>(parsed));
    }
    if (sizes.empty()) {
        throw std::invalid_argument("at least one set count is required");
    }
    return sizes;
}

void add_checksum(Measurement& measurement,
                  const std::vector<gpu_rta::RtaSetResult>& results,
                  std::uint32_t offset) {
    for (std::size_t i = 0; i < results.size(); ++i) {
        std::uint64_t value =
            (static_cast<std::uint64_t>(results[i].schedulable) << 63) |
            (static_cast<std::uint64_t>(
                 results[i].first_failing_task) << 32) |
            results[i].total_iterations;
        value ^= static_cast<std::uint64_t>(offset + i);
        measurement.checksum ^= value;
        measurement.checksum *= UINT64_C(1099511628211);
    }
}

void write_row(std::ostream& out,
               const Measurement& measurement,
               std::uint32_t n_tasks,
               double utilization,
               std::uint32_t num_sets,
               std::uint32_t chunk_size,
               std::uint32_t threads,
               double generation_ms) {
    const double end_to_end_ms =
        generation_ms + measurement.host_pipeline_ms;
    out << measurement.implementation << ',' << n_tasks << ','
        << std::fixed << std::setprecision(6) << utilization << ','
    << num_sets << ',' << chunk_size << ','
    << (threads == 0 ? std::string("NA") : std::to_string(threads))
    << ','
        << generation_ms << ',' << measurement.compute_ms << ','
        << measurement.host_pipeline_ms << ',' << measurement.h2d_ms << ','
        << measurement.kernel_ms << ',' << measurement.d2h_ms << ','
        << end_to_end_ms << ','
        << (measurement.compute_ms > 0.0
                ? num_sets * 1000.0 / measurement.compute_ms : 0.0)
        << ','
        << (end_to_end_ms > 0.0 ? num_sets * 1000.0 / end_to_end_ms : 0.0)
        << ',' << measurement.checksum << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::uint32_t> sizes{
            1000, 10000, 100000, 1000000, 10000000};
        std::uint32_t n_tasks = 16;
        std::uint32_t chunk_size = 50000;
        double utilization = 0.8;
        std::uint64_t seed = UINT64_C(7640891576956012809);
        std::string output_path = "results/phase10_rta_throughput.csv";

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--sizes" && i + 1 < argc) {
                sizes = parse_sizes(argv[++i]);
            } else if (arg == "--tasks" && i + 1 < argc) {
                n_tasks = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--chunk-size" && i + 1 < argc) {
                chunk_size = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--utilization" && i + 1 < argc) {
                utilization = std::stod(argv[++i]);
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else {
                throw std::invalid_argument("unknown or incomplete argument: " +
                                            arg);
            }
        }
        if (n_tasks == 0 || n_tasks > gpu_rta::MAX_TASKS ||
            chunk_size == 0 || !(utilization > 0.0)) {
            throw std::invalid_argument("invalid benchmark configuration");
        }

        std::ofstream output(output_path);
        if (!output) {
            throw std::runtime_error("unable to open output: " + output_path);
        }
        output << "implementation,n_tasks,utilization,num_sets,chunk_size,"
                  "threads,generation_ms,compute_only_ms,host_pipeline_ms,"
                  "h2d_ms,kernel_ms,d2h_ms,end_to_end_ms,"
                  "compute_sets_per_sec,end_to_end_sets_per_sec,checksum\n";

        const std::uint32_t omp_threads =
            static_cast<std::uint32_t>(omp_get_max_threads());
        std::cout << "Using " << omp_threads
                  << " OpenMP threads; chunk size " << chunk_size << '\n';

        for (const std::uint32_t num_sets : sizes) {
            Measurement serial{"serial", 1};
            Measurement openmp{"openmp", omp_threads};
            Measurement cuda{"cuda-thread-per-set", 0};
            Measurement opencl{"opencl-thread-per-set", 0};
            std::unique_ptr<gpu_rta::OpenClRtaSession> opencl_session;
            double generation_ms = 0.0;

            for (std::uint32_t offset = 0; offset < num_sets;) {
                const std::uint32_t count =
                    std::min(chunk_size, num_sets - offset);
                gpu_rta::GeneratorConfig config;
                config.seed = gpu_rta::mix64(
                    seed ^ static_cast<std::uint64_t>(offset));
                config.num_sets = count;
                config.num_tasks = n_tasks;
                config.target_utilization = utilization;

                const auto generation_start = Clock::now();
                const gpu_rta::Batch batch =
                    gpu_rta::generate_batch(config);
                generation_ms +=
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - generation_start).count();

                omp_set_num_threads(1);
                auto start = Clock::now();
                const std::vector<gpu_rta::RtaSetResult> serial_results =
                    gpu_rta::rta_batch(batch);
                const double serial_ms =
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - start).count();
                serial.compute_ms += serial_ms;
                serial.host_pipeline_ms += serial_ms;
                add_checksum(serial, serial_results, offset);

                omp_set_num_threads(static_cast<int>(omp_threads));
                start = Clock::now();
                const std::vector<gpu_rta::RtaSetResult> openmp_results =
                    gpu_rta::rta_batch_openmp(
                        batch, gpu_rta::OpenMpSchedule::Static);
                const double openmp_ms =
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - start).count();
                openmp.compute_ms += openmp_ms;
                openmp.host_pipeline_ms += openmp_ms;
                add_checksum(openmp, openmp_results, offset);

                start = Clock::now();
                const gpu_rta::CudaRtaOutput cuda_results =
                    gpu_rta::rta_batch_cuda(batch, 128, false);
                const double cuda_wall_ms =
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - start).count();
                cuda.host_pipeline_ms += cuda_wall_ms;
                cuda.h2d_ms += cuda_results.timing.h2d_ms;
                cuda.kernel_ms += cuda_results.timing.kernel_ms;
                cuda.d2h_ms += cuda_results.timing.d2h_ms;
                cuda.compute_ms += cuda_results.timing.kernel_ms;
                add_checksum(cuda, cuda_results.sets, offset);

                if (!opencl_session) {
                    start = Clock::now();
                    opencl_session =
                        std::make_unique<gpu_rta::OpenClRtaSession>(
                            chunk_size, false);
                    opencl.host_pipeline_ms +=
                        std::chrono::duration<double, std::milli>(
                            Clock::now() - start).count();
                }
                start = Clock::now();
                const gpu_rta::OpenClRtaOutput opencl_results =
                    opencl_session->run(batch);
                const double opencl_wall_ms =
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - start).count();
                opencl.host_pipeline_ms += opencl_wall_ms;
                opencl.h2d_ms += opencl_results.timing.h2d_ms;
                opencl.kernel_ms += opencl_results.timing.kernel_ms;
                opencl.d2h_ms += opencl_results.timing.d2h_ms;
                opencl.compute_ms += opencl_results.timing.kernel_ms;
                add_checksum(opencl, opencl_results.sets, offset);
                offset += count;
            }

            if (serial.checksum != openmp.checksum ||
                serial.checksum != cuda.checksum ||
                serial.checksum != opencl.checksum) {
                throw std::runtime_error(
                    "RTA output mismatch between implementations at " +
                    std::to_string(num_sets) + " sets");
            }
            write_row(output, serial, n_tasks, utilization, num_sets,
                      chunk_size, serial.threads, generation_ms);
            write_row(output, openmp, n_tasks, utilization, num_sets,
                      chunk_size, openmp.threads, generation_ms);
            write_row(output, cuda, n_tasks, utilization, num_sets,
                      chunk_size, cuda.threads, generation_ms);
            write_row(output, opencl, n_tasks, utilization, num_sets,
                      chunk_size, opencl.threads, generation_ms);
            output.flush();
            std::cout << "Completed " << num_sets << " sets; checksum "
                      << serial.checksum << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Phase 10 RTA throughput failed: "
                  << error.what() << '\n';
        return 1;
    }
}
