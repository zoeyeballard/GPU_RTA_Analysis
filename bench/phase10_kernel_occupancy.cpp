// Writes compiler/runtime-derived kernel properties and theoretical
// occupancy for every CUDA kernel variant. `used_in` names the block size
// the code paths actually launch with; other rows are a sweep for context.
#include "kernel_info.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string path = "results/profiling/phase10_theoretical_occupancy.csv";
    if (argc == 3 && std::string(argv[1]) == "--output") path = argv[2];
    std::ofstream out(path);
    if (!out) {
        std::cerr << "cannot write " << path << '\n';
        return 1;
    }
    out << "kernel,block_size,used_in,registers_per_thread,"
           "local_bytes_per_thread,static_shared_bytes,active_blocks_per_sm,"
           "active_warps_per_sm,max_warps_per_sm,theoretical_occupancy_pct\n";
    using Query = gpu_rta::KernelStaticInfo (*)(int);
    struct Entry { Query query; int used; const char* used_in; };
    const Entry entries[] = {
        {gpu_rta::rta_thread_per_set_kernel_info, 128,
         "RTA thread-per-set: Phase 10 throughput and hybrid session"},
        {gpu_rta::rta_warp_per_set_kernel_info, 256,
         "RTA warp-per-set: Phase 10 mapping ablation (all binning/streams)"},
        {gpu_rta::simulator_thread_trial_kernel_info, 256,
         "simulator thread-per-trial: Phase 9/10 (all binning)"},
        {gpu_rta::simulator_warp_set_kernel_info, 256,
         "simulator warp-per-set: Phase 9/10 (all binning)"},
        {gpu_rta::reduce_trials_kernel_info, 256,
         "custom per-set reduction (CUB path launches CUB kernels)"},
    };
    for (const Entry& entry : entries) {
        for (int block : {32, 64, 128, 256, 512, 1024}) {
            const gpu_rta::KernelStaticInfo info = entry.query(block);
            out << info.kernel << ',' << block << ','
                << (block == entry.used ? std::string('"' + std::string(entry.used_in) + '"')
                                        : std::string("sweep"))
                << ',' << info.registers_per_thread << ','
                << info.local_bytes_per_thread << ','
                << info.static_shared_bytes << ','
                << info.active_blocks_per_sm << ','
                << info.active_warps_per_sm << ',' << info.max_warps_per_sm
                << ',' << std::fixed << std::setprecision(2)
                << info.theoretical_occupancy_pct << '\n';
            out.unsetf(std::ios::fixed);
        }
    }
    std::cout << "Wrote " << path << '\n';
    return 0;
}
