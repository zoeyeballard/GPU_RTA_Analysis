#include "rta_phase5.hpp"
#include "generator.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>

int main() {
    std::ofstream bench("results/rta_phase5_bench.csv");
    bench << "variant,streams,n_tasks,utilization,num_sets,block_size,"
             "h2d_ms,kernel_ms,d2h_ms,kernel_sets_per_sec,"
             "end_to_end_sets_per_sec,avg_iters_per_set\n";

    for (std::uint32_t n : {4u, 8u, 16u}) {
        for (double utilization : {0.5, 0.8, 1.0}) {
            gpu_rta::GeneratorConfig config;
            config.num_sets = 100000;
            config.num_tasks = n;
            config.target_utilization = utilization;
            const gpu_rta::Batch batch = gpu_rta::generate_batch(config);

            gpu_rta::CudaRtaOutput thread =
                gpu_rta::rta_batch_cuda(batch, 128, false);
            std::uint64_t thread_iters = 0;
            for (const gpu_rta::RtaSetResult& set : thread.sets) {
                thread_iters += set.total_iterations;
            }
            const double thread_end_ms =
                thread.timing.h2d_ms + thread.timing.kernel_ms +
                thread.timing.d2h_ms;
            bench << "thread-per-set,0," << n << ','
                  << std::fixed << std::setprecision(6) << utilization
                  << ',' << batch.num_sets << ",128,"
                  << thread.timing.h2d_ms << ','
                  << thread.timing.kernel_ms << ','
                  << thread.timing.d2h_ms << ','
                  << batch.num_sets * 1000.0 /
                         thread.timing.kernel_ms << ','
                  << batch.num_sets * 1000.0 / thread_end_ms << ','
                  << static_cast<double>(thread_iters) /
                         batch.num_sets << '\n';

            for (gpu_rta::RtaPhase5Variant variant :
                 {gpu_rta::RtaPhase5Variant::WarpNoBin,
                  gpu_rta::RtaPhase5Variant::WarpProxyBin,
                  gpu_rta::RtaPhase5Variant::WarpOracleBin}) {
                for (bool streams : {false, true}) {
                    gpu_rta::RtaPhase5Result result =
                        gpu_rta::rta_batch_phase5(
                            batch, variant, streams, 256, false);
                    std::uint64_t iterations = 0;
                    for (const gpu_rta::RtaSetResult& set : result.output.sets) {
                        iterations += set.total_iterations;
                    }
                    const double end_ms =
                        result.output.timing.h2d_ms +
                        result.output.timing.kernel_ms +
                        result.output.timing.d2h_ms;
                    const char* name =
                        variant == gpu_rta::RtaPhase5Variant::WarpNoBin
                            ? "warp-no-bin"
                            : variant == gpu_rta::RtaPhase5Variant::WarpProxyBin
                                ? "warp-proxy-bin"
                                : "warp-oracle-bin";
                    bench << name << ',' << streams << ',' << n << ','
                          << std::fixed << std::setprecision(6) << utilization
                          << ',' << batch.num_sets << ','
                          << result.selected_block_size << ','
                          << result.output.timing.h2d_ms << ','
                          << result.output.timing.kernel_ms << ','
                          << result.output.timing.d2h_ms << ','
                          << batch.num_sets * 1000.0 /
                                 result.output.timing.kernel_ms << ','
                          << batch.num_sets * 1000.0 / end_ms << ','
                          << static_cast<double>(iterations) /
                                 batch.num_sets << '\n';
                }
            }
        }
    }
    bench.close();
    std::cout << "Wrote results/rta_phase5_bench.csv\n";
    return 0;
}
