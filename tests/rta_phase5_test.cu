#include "rta_phase5.hpp"
#include "rta.hpp"
#include "generator.hpp"
#include "test_evidence.hpp"

#include <cstdio>

int main() {
    gpu_rta::GeneratorConfig config;
    config.seed = 0x123456789abcdef0ULL;
    config.num_sets = 20000;
    for (std::uint32_t n : {4u, 16u, 32u}) {
        config.num_tasks = n;
        for (double utilization : {0.5, 0.8, 1.0}) {
            config.target_utilization = utilization;
            const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
            const std::vector<gpu_rta::RtaSetResult> cpu =
                gpu_rta::rta_batch(batch);

            for (gpu_rta::RtaPhase5Variant variant :
                 {gpu_rta::RtaPhase5Variant::WarpNoBin,
                  gpu_rta::RtaPhase5Variant::WarpProxyBin,
                  gpu_rta::RtaPhase5Variant::WarpOracleBin}) {
                for (bool streams : {false, true}) {
                    gpu_rta::RtaPhase5Result gpu =
                        gpu_rta::rta_batch_phase5(
                            batch, variant, streams, 256, true);
                    for (std::size_t s = 0; s < cpu.size(); ++s) {
                        const gpu_rta::RtaSetResult& a = cpu[s];
                        const gpu_rta::RtaSetResult& b = gpu.output.sets[s];
                        if (a.schedulable != b.schedulable ||
                            a.first_failing_task != b.first_failing_task ||
                            a.total_iterations != b.total_iterations ||
                            a.tasks.size() != b.tasks.size()) {
                            std::fprintf(stderr,
                                         "Phase5 mismatch n=%u U=%.2f variant=%d streams=%d set=%zu\n",
                                         n, utilization, static_cast<int>(variant),
                                         streams, s);
                            return 1;
                        }
                        for (std::size_t i = 0; i < a.tasks.size(); ++i) {
                            if (a.tasks[i].response_time != b.tasks[i].response_time ||
                                a.tasks[i].iterations != b.tasks[i].iterations) {
                                std::fprintf(stderr,
                                             "Phase5 full mismatch n=%u set=%zu task=%zu\n",
                                             n, s, i);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    std::puts("Phase5 I1/I5: PASS (54 variants/cells)");
    gpu_rta_test::append_evidence(
        "I1", "rta_phase5_test", "PASS", 20000, 54, "4;16;32",
        "0.50;0.80;1.00", "thread/warp, proxy/oracle, streams", 1,
        "Exact CPU comparison including full per-task responses");
    gpu_rta_test::append_evidence(
        "I5", "rta_phase5_streams_i5", "PASS", 20000, 54, "4;16;32",
        "0.50;0.80;1.00", "thread/warp, proxy/oracle, streams on/off", 1,
        "Every variant matched CPU output with and without streams");
    return 0;
}
