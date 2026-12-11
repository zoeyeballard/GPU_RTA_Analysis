#include "generator.hpp"

#include <nvtx3/nvToolsExt.h>
#include "rta.hpp"
#include "rta_cuda.hpp"
#include "rta_phase5.hpp"
#include "rng.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Waste {
    std::uint64_t groups = 0;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
}

void require_parity(
    const std::vector<gpu_rta::RtaSetResult>& reference,
    const std::vector<gpu_rta::RtaSetResult>& actual) {
    if (reference.size() != actual.size()) {
        throw std::runtime_error("RTA mapping output size mismatch");
    }
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (reference[i].schedulable != actual[i].schedulable ||
            reference[i].first_failing_task != actual[i].first_failing_task ||
            reference[i].total_iterations != actual[i].total_iterations) {
            throw std::runtime_error(
                "RTA mapping parity failure at set " + std::to_string(i));
        }
    }
}

Waste summarize(std::vector<double> fractions) {
    Waste result;
    if (fractions.empty()) return result;
    std::sort(fractions.begin(), fractions.end());
    result.groups = fractions.size();
    result.mean =
        std::accumulate(fractions.begin(), fractions.end(), 0.0) /
        fractions.size();
    result.p50 = fractions[(fractions.size() - 1) / 2];
    result.p95 = fractions[static_cast<std::size_t>(
        0.95 * static_cast<double>(fractions.size() - 1))];
    return result;
}

Waste thread_per_set_waste(
    const std::vector<gpu_rta::RtaSetResult>& results) {
    std::vector<double> fractions;
    for (std::size_t begin = 0; begin < results.size(); begin += 32) {
        const std::size_t end = std::min(results.size(), begin + 32);
        std::uint32_t maximum = 0;
        std::uint64_t sum = 0;
        for (std::size_t set = begin; set < end; ++set) {
            maximum = std::max(maximum, results[set].total_iterations);
            sum += results[set].total_iterations;
        }
        if (maximum != 0) {
            fractions.push_back(
                1.0 - static_cast<double>(sum) /
                          (static_cast<double>(end - begin) * maximum));
        }
    }
    return summarize(std::move(fractions));
}

Waste warp_per_set_waste(
    const std::vector<gpu_rta::RtaSetResult>& results,
    const gpu_rta::Batch& batch) {
    std::vector<double> fractions;
    for (std::uint32_t set = 0; set < batch.num_sets; ++set) {
        std::uint32_t maximum = 0;
        std::uint64_t sum = 0;
        for (std::uint32_t lane = 0; lane < batch.n[set]; ++lane) {
            const std::uint32_t iterations =
                results[set].tasks[lane].iterations;
            maximum = std::max(maximum, iterations);
            sum += iterations;
        }
        if (maximum != 0) {
            fractions.push_back(
                1.0 - static_cast<double>(sum) /
                          (static_cast<double>(batch.n[set]) * maximum));
        }
    }
    return summarize(std::move(fractions));
}

void write_row(std::ostream& out,
               const std::string& implementation,
               const std::string& mapping,
               const std::string& binning,
               bool streams,
               std::uint32_t n_tasks,
               double utilization,
               std::uint32_t num_sets,
               std::uint32_t block_size,
               double generation_ms,
               double api_ms,
               double kernel_ms,
               double h2d_ms,
               double d2h_ms) {
    const double end_to_end_ms = generation_ms + api_ms;
    out << implementation << ',' << mapping << ',' << binning << ','
        << (streams ? "true" : "false") << ',' << n_tasks << ','
        << std::fixed << std::setprecision(6) << utilization << ','
        << num_sets << ',' << block_size << ',' << generation_ms << ','
        << api_ms << ',' << kernel_ms << ',' << h2d_ms << ',' << d2h_ms
        << ',' << end_to_end_ms << ','
        << (kernel_ms > 0.0 ? num_sets * 1000.0 / kernel_ms : 0.0) << ','
        << (end_to_end_ms > 0.0
                ? num_sets * 1000.0 / end_to_end_ms : 0.0)
        << ",true\n";
}

void write_waste(std::ostream& out,
                 const std::string& mapping,
                 const std::string& binning,
                 bool streams,
                 std::uint32_t n_tasks,
                 double utilization,
                 std::uint32_t num_sets,
                 const Waste& waste) {
    out << mapping << ',' << binning << ','
        << (streams ? "true" : "false") << ',' << n_tasks << ','
        << std::fixed << std::setprecision(6) << utilization << ','
        << num_sets << ',' << waste.groups << ',' << std::setprecision(8)
        << waste.mean << ',' << waste.p50 << ',' << waste.p95 << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::uint32_t num_sets = 100000;
        std::string output_path =
            "results/phase10_rta_mapping_ablations.csv";
        std::string divergence_path =
            "results/phase10_rta_warp_divergence.csv";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--sets" && i + 1 < argc) {
                num_sets = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--divergence-output" && i + 1 < argc) {
                divergence_path = argv[++i];
            } else {
                throw std::invalid_argument("unknown or incomplete argument: " +
                                            arg);
            }
        }
        if (num_sets == 0) {
            throw std::invalid_argument("set count must be positive");
        }

        std::ofstream output(output_path);
        std::ofstream divergence(divergence_path);
        if (!output || !divergence) {
            throw std::runtime_error(
                "unable to create RTA mapping benchmark outputs");
        }
        output
            << "implementation,mapping,binning,streams,n_tasks,"
               "utilization,num_sets,block_size,generation_ms,api_wall_ms,"
               "compute_only_kernel_ms,h2d_ms,d2h_ms,end_to_end_ms,"
               "kernel_sets_per_sec,end_to_end_sets_per_sec,parity_pass\n";
        divergence
            << "mapping,binning,streams,n_tasks,utilization,num_sets,"
               "warp_groups,mean_iteration_work_waste_fraction,"
               "median_iteration_work_waste_fraction,"
               "p95_iteration_work_waste_fraction\n";

        for (std::uint32_t n_tasks : {4u, 8u, 16u, 32u}) {
            for (double utilization : {0.5, 0.8, 1.0}) {
                gpu_rta::GeneratorConfig config;
                config.seed = UINT64_C(7640891576956012809);
                config.num_sets = num_sets;
                config.num_tasks = n_tasks;
                config.target_utilization = utilization;
                const auto generation_start = Clock::now();
                const gpu_rta::Batch batch =
                    gpu_rta::generate_batch(config);
                const double generation_ms =
                    elapsed_ms(generation_start);

                const auto serial_start = Clock::now();
                const std::vector<gpu_rta::RtaSetResult> cpu =
                    gpu_rta::rta_batch(batch);
                const double serial_ms = elapsed_ms(serial_start);
                write_row(output, "cpu-serial", "serial", "none", false,
                          n_tasks, utilization, num_sets, 0, generation_ms,
                          serial_ms, serial_ms, 0.0, 0.0);

                gpu_rta::GeneratorConfig warm_config = config;
                warm_config.num_sets = std::min<std::uint32_t>(128, num_sets);
                const gpu_rta::Batch warm_batch =
                    gpu_rta::generate_batch(warm_config);
                gpu_rta::rta_batch_cuda(warm_batch, 128, false);

                // NVTX labels let profile_phase10_ncu.sh select one variant
                // per Nsight Compute run (--nvtx-include "<label>]").
                nvtxRangePushA("ncu_rta_thread-per-set_none_streams-off");
                const auto thread_start = Clock::now();
                const gpu_rta::CudaRtaOutput thread =
                    gpu_rta::rta_batch_cuda(batch, 128, false);
                const double thread_api_ms = elapsed_ms(thread_start);
                nvtxRangePop();
                require_parity(cpu, thread.sets);
                write_row(output, "cuda", "thread-per-set", "none", false,
                          n_tasks, utilization, num_sets, 128, generation_ms,
                          thread_api_ms, thread.timing.kernel_ms,
                          thread.timing.h2d_ms, thread.timing.d2h_ms);

                const std::vector<gpu_rta::RtaSetResult> thread_full =
                    gpu_rta::rta_batch_cuda(batch, 128, true).sets;
                write_waste(
                    divergence, "thread-per-set", "none", false, n_tasks,
                    utilization, num_sets,
                    thread_per_set_waste(thread_full));

                for (gpu_rta::RtaPhase5Variant variant :
                     {gpu_rta::RtaPhase5Variant::WarpNoBin,
                      gpu_rta::RtaPhase5Variant::WarpProxyBin,
                      gpu_rta::RtaPhase5Variant::WarpOracleBin}) {
                    const std::string binning =
                        variant == gpu_rta::RtaPhase5Variant::WarpNoBin
                            ? "none"
                            : variant ==
                                      gpu_rta::RtaPhase5Variant::WarpProxyBin
                                  ? "proxy" : "oracle";
                    for (bool streams : {false, true}) {
                        const std::string label =
                            "ncu_rta_warp-per-set_" + binning +
                            (streams ? "_streams-on" : "_streams-off");
                        nvtxRangePushA(label.c_str());
                        const auto start = Clock::now();
                        const gpu_rta::RtaPhase5Result result =
                            gpu_rta::rta_batch_phase5(
                                batch, variant, streams, 256, false);
                        const double api_ms = elapsed_ms(start);
                        nvtxRangePop();
                        require_parity(cpu, result.output.sets);
                        write_row(
                            output, "cuda", "warp-per-set", binning,
                            streams, n_tasks, utilization, num_sets,
                            result.selected_block_size, generation_ms,
                            api_ms, result.output.timing.kernel_ms,
                            result.output.timing.h2d_ms,
                            result.output.timing.d2h_ms);
                    }
                }

                const gpu_rta::RtaPhase5Result warp_full =
                    gpu_rta::rta_batch_phase5(
                        batch, gpu_rta::RtaPhase5Variant::WarpNoBin,
                        false, 256, true);
                require_parity(cpu, warp_full.output.sets);
                write_waste(
                    divergence, "warp-per-set", "none", false, n_tasks,
                    utilization, num_sets,
                    warp_per_set_waste(warp_full.output.sets, batch));
                output.flush();
                divergence.flush();
                std::cout << "Finished RTA mapping n=" << n_tasks
                          << " U=" << utilization << '\n';
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Phase 10 RTA mapping benchmark failed: "
                  << error.what() << '\n';
        return 1;
    }
}
