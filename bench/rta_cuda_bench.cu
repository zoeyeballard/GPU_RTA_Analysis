#include "rta_cuda.hpp"

#include "generator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::uint32_t num_sets = 100000;
    std::uint32_t num_tasks = 16;
    double utilization = 0.8;
    std::string output = "results/rta_cuda_bench.csv";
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
    const gpu_rta::Batch batch = gpu_rta::generate_batch(config);

    std::ofstream sweep("results/rta_cuda_block_sweep.csv");
    sweep << "block_size,h2d_ms,kernel_ms,d2h_ms,sets_per_sec,"
             "kernel_sets_per_sec,end_to_end_sets_per_sec\n";

    std::uint32_t selected_block = 128;
    double best_kernel = -1.0;
    for (int block : {32, 64, 128, 256, 512}) {
        std::vector<double> h2d, kernel, d2h;
        gpu_rta::CudaRtaOutput result;
        for (int run = 0; run < 5; ++run) {
            result = gpu_rta::rta_batch_cuda(batch, block, false);
            h2d.push_back(result.timing.h2d_ms);
            kernel.push_back(result.timing.kernel_ms);
            d2h.push_back(result.timing.d2h_ms);
        }
        const double mh2d = median(h2d);
        const double mkernel = median(kernel);
        const double md2h = median(d2h);
        const double end_ms = mh2d + mkernel + md2h;
        const double kernel_rate = num_sets * 1000.0 / mkernel;
        const double end_rate = num_sets * 1000.0 / end_ms;
        sweep << block << ',' << mh2d << ',' << mkernel << ',' << md2h
              << ',' << end_rate << ',' << kernel_rate << ',' << end_rate
              << '\n';
        if (kernel_rate > best_kernel) {
            best_kernel = kernel_rate;
            selected_block = block;
        }
    }

    std::ofstream bench(output);
    bench << "impl,layout,n_tasks,utilization,num_sets,block_size,"
             "h2d_ms,kernel_ms,d2h_ms,kernel_sets_per_sec,"
             "end_to_end_sets_per_sec,avg_iters_per_set\n";
    gpu_rta::CudaRtaOutput full =
        gpu_rta::rta_batch_cuda(batch, selected_block, true);
    std::uint64_t iterations = 0;
    for (const gpu_rta::RtaSetResult& set : full.sets) {
        iterations += set.total_iterations;
    }
    const double avg = static_cast<double>(iterations) /
                       static_cast<double>(num_sets);
    const double end_ms =
        full.timing.h2d_ms + full.timing.kernel_ms + full.timing.d2h_ms;
    bench << "cuda-thread-per-set,task-major," << num_tasks << ','
          << std::fixed << std::setprecision(6) << utilization << ','
          << num_sets << ',' << selected_block << ','
          << full.timing.h2d_ms << ',' << full.timing.kernel_ms << ','
          << full.timing.d2h_ms << ','
          << num_sets * 1000.0 / full.timing.kernel_ms << ','
          << num_sets * 1000.0 / end_ms << ',' << avg << '\n';

    std::cout << "Selected block size " << selected_block << "\n";
    return 0;
}
