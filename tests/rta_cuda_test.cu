#include "generator.hpp"
#include "rta_cuda.hpp"
#include "rta.hpp"
#include "test_evidence.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool same(const gpu_rta::RtaSetResult& a,
          const gpu_rta::RtaSetResult& b, bool full) {
    if (a.schedulable != b.schedulable ||
        a.first_failing_task != b.first_failing_task ||
        a.total_iterations != b.total_iterations ||
        a.tasks.size() != b.tasks.size()) {
        return false;
    }
    if (full) {
        for (std::size_t i = 0; i < a.tasks.size(); ++i) {
            if (a.tasks[i].response_time != b.tasks[i].response_time ||
                a.tasks[i].iterations != b.tasks[i].iterations) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    gpu_rta::GeneratorConfig config;
    config.seed = 0x123456789abcdef0ULL;
    config.num_sets = 200000;
    config.num_tasks = 32;

    if (argc > 1 && std::strcmp(argv[1], "--i5") == 0) {
        config.num_sets = 1000;
        config.num_tasks = 8;
        config.target_utilization = 0.8;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        const std::vector<gpu_rta::RtaSetResult> cpu =
            gpu_rta::rta_batch(batch);
        for (int block : {32, 64, 128, 256, 512}) {
            const gpu_rta::CudaRtaOutput gpu =
                gpu_rta::rta_batch_cuda(batch, block, true);
            for (std::size_t s = 0; s < cpu.size(); ++s) {
                if (!same(cpu[s], gpu.sets[s], true)) {
                    std::fprintf(stderr,
                                 "CUDA RTA I5 mismatch block=%d set=%zu\n",
                                 block, s);
                    return 1;
                }
            }
        }
        gpu_rta_test::append_evidence(
            "I5", "rta_cuda_i5", "PASS", 1000, 5, "8",
            "0.80", "CUDA RTA blocks 32;64;128;256;512", 1,
            "Full CPU/GPU output equality across launch block sizes");
        std::puts("I5 CUDA RTA block-size matrix: PASS");
        return 0;
    }

    for (double utilization : {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}) {
        config.target_utilization = utilization;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        const std::vector<gpu_rta::RtaSetResult> cpu =
            gpu_rta::rta_batch(batch);
        gpu_rta::CudaRtaOutput gpu =
            gpu_rta::rta_batch_cuda(batch, 128, true);
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            if (!same(cpu[i], gpu.sets[i], true)) {
                std::fprintf(stderr,
                             "CUDA RTA mismatch U=%.2f set=%zu\n",
                             utilization, i);
                return 1;
            }
        }
    }

    std::puts("CUDA RTA I1: PASS (1,200,000 sets across U=0.5,0.6,0.7,0.8,0.9,1.0)");
    gpu_rta_test::append_evidence(
        "I1", "rta_cuda_test", "PASS", 200000, 6, "32",
        "0.50;0.60;0.70;0.80;0.90;1.00", "WCET/RTA", 1,
        "Full schedulability, failure index, iteration and per-task R checks");
    return 0;
}
