#include "generator.hpp"
#include "rta.hpp"
#include "rta_cuda.hpp"
#include "rta_opencl.hpp"
#include "rta_openmp.hpp"

#include <omp.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint64_t checksum(
    const std::vector<gpu_rta::RtaSetResult>& results,
    std::uint64_t previous) {
    for (const gpu_rta::RtaSetResult& result : results) {
        const std::uint64_t value =
            (static_cast<std::uint64_t>(result.schedulable) << 63) |
            (static_cast<std::uint64_t>(result.first_failing_task) << 32) |
            result.total_iterations;
        previous ^= value;
        previous *= UINT64_C(1099511628211);
    }
    return previous;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string implementation = "openmp";
        std::uint32_t num_sets = 200000;
        std::uint32_t num_tasks = 16;
        std::uint32_t repeats = 20;
        double utilization = 0.8;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--implementation" && i + 1 < argc) {
                implementation = argv[++i];
            } else if (argument == "--sets" && i + 1 < argc) {
                num_sets =
                    static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (argument == "--tasks" && i + 1 < argc) {
                num_tasks =
                    static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (argument == "--repeats" && i + 1 < argc) {
                repeats =
                    static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (argument == "--utilization" && i + 1 < argc) {
                utilization = std::stod(argv[++i]);
            } else {
                throw std::invalid_argument(
                    "unknown or incomplete argument: " + argument);
            }
        }
        if (implementation != "serial" && implementation != "openmp" &&
            implementation != "cuda" && implementation != "opencl") {
            throw std::invalid_argument(
                "implementation must be serial, openmp, cuda, or opencl");
        }
        if (num_sets == 0 || num_tasks == 0 ||
            num_tasks > gpu_rta::MAX_TASKS || repeats == 0 ||
            !(utilization > 0.0 && utilization <= 1.0)) {
            throw std::invalid_argument("invalid profiling workload");
        }
        omp_set_num_threads(implementation == "serial" ? 1
                                                        : omp_get_max_threads());
        gpu_rta::GeneratorConfig config;
        config.seed = UINT64_C(7640891576956012809);
        config.num_sets = num_sets;
        config.num_tasks = num_tasks;
        config.target_utilization = utilization;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);

        std::unique_ptr<gpu_rta::OpenClRtaSession> opencl_session;
        if (implementation == "opencl") {
            opencl_session =
                std::make_unique<gpu_rta::OpenClRtaSession>(num_sets, false);
        }
        std::uint64_t result_checksum = UINT64_C(1469598103934665603);
        for (std::uint32_t run = 0; run < repeats; ++run) {
            if (implementation == "serial") {
                result_checksum =
                    checksum(gpu_rta::rta_batch(batch), result_checksum);
            } else if (implementation == "openmp") {
                result_checksum = checksum(
                    gpu_rta::rta_batch_openmp(
                        batch, gpu_rta::OpenMpSchedule::Static),
                    result_checksum);
            } else if (implementation == "cuda") {
                result_checksum = checksum(
                    gpu_rta::rta_batch_cuda(batch, 128, false).sets,
                    result_checksum);
            } else {
                result_checksum = checksum(
                    opencl_session->run(batch).sets, result_checksum);
            }
        }
        std::cout << implementation << " profile workload complete; checksum="
                  << result_checksum << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "RTA profiling workload failed: " << error.what() << '\n';
        return 1;
    }
}
