#include "generator.hpp"
#include "simulator.hpp"
#include "simulator_openmp.hpp"
#include "simulator_cuda.hpp"
#include "rta.hpp"
#include "test_evidence.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <omp.h>

namespace {

bool same(const gpu_rta::SetSimulationResult& a,
          const gpu_rta::SetSimulationResult& b) {
    return a.total_jobs == b.total_jobs &&
           a.total_misses == b.total_misses &&
           a.trials_with_miss == b.trials_with_miss &&
           a.max_event_count == b.max_event_count;
}

}  // namespace

int main(int argc, char** argv) {
    gpu_rta::GeneratorConfig config;
    config.seed = 0x123456789abcdef0ULL;
    config.num_sets = 100000;
    config.num_tasks = 16;
    config.deadline_mode = gpu_rta::DeadlineMode::Constrained;

    gpu_rta::QuantileTable uniform =
        gpu_rta::make_uniform_table(0.5);
    gpu_rta::QuantileTable lognormal =
        gpu_rta::make_lognormal_table(0.6, 0.35);
    gpu_rta::QuantileTable empirical =
        gpu_rta::make_synthetic_empirical_table();

    gpu_rta::SimulationConfig simulation;
    simulation.mode = gpu_rta::ExecutionMode::Stochastic;
    simulation.trials = 4;
    simulation.horizon_factor = 10;

    if (argc > 1 && std::strcmp(argv[1], "--lane-stride") == 0) {
        config.num_sets = 1000;
        config.num_tasks = 8;
        config.target_utilization = 0.8;
        const gpu_rta::Batch batch64 = gpu_rta::generate_batch(config);
        simulation.trials = 64;
        simulation.horizon_factor = 2;
        const std::vector<gpu_rta::SetSimulationResult> cpu64 =
            gpu_rta::simulate_batch_openmp(
                batch64, simulation, uniform);
        using gpu_rta::SimulatorCudaBinning;
        using gpu_rta::SimulatorCudaMapping;
        using gpu_rta::SimulatorCudaReduction;
        for (SimulatorCudaReduction reduction :
             {SimulatorCudaReduction::Cub,
              SimulatorCudaReduction::CustomKernel}) {
            const auto run = [&](SimulatorCudaMapping mapping,
                                 SimulatorCudaBinning binning) {
                return gpu_rta::simulate_batch_cuda(
                    batch64, simulation, uniform, mapping, binning, 256,
                    gpu_rta::SimulatorCudaRng::CounterBased, reduction);
            };
            const auto warp64 =
                run(SimulatorCudaMapping::WarpPerSet,
                    SimulatorCudaBinning::None);
            const auto thread64 =
                run(SimulatorCudaMapping::ThreadPerTrial,
                    SimulatorCudaBinning::None);
            const auto binned64 =
                run(SimulatorCudaMapping::WarpPerSet,
                    SimulatorCudaBinning::EventEstimate);
            for (std::uint32_t s = 0; s < batch64.num_sets; ++s) {
                if (!same(cpu64[s], warp64.sets[s]) ||
                    !same(cpu64[s], thread64.sets[s]) ||
                    !same(cpu64[s], binned64.sets[s])) {
                    std::fprintf(stderr,
                                 "64-trial mapping/reduction mismatch "
                                 "reduction=%s set=%u\n",
                                 gpu_rta::reduction_name(reduction), s);
                    return 1;
                }
            }
            std::printf("64-trial lane-stride with %s reduction: PASS\n",
                        gpu_rta::reduction_name(reduction));
        }
        std::puts("Warp-per-set 64-trial lane-stride: PASS");
        gpu_rta_test::append_evidence(
            "I4", "sim_cuda_lane_stride", "PASS", 1000, 3, "8",
            "0.80", "uniform;warp/thread;event-binned", 64,
            "64 trials matched CPU for warp, thread-per-trial, and proxy binning");
        gpu_rta_test::append_evidence(
            "I4", "sim_cuda_lane_stride_reductions", "PASS", 1000, 6, "8",
            "0.80", "uniform;warp/thread;event-binned;CUB and custom reductions",
            64, "64 trials matched CPU with CUB segmented and custom-kernel reductions");
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "--i5") == 0) {
        config.num_sets = 1000;
        config.num_tasks = 8;
        config.target_utilization = 0.8;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        simulation.trials = 64;
        simulation.horizon_factor = 2;

        omp_set_num_threads(1);
        const auto cpu_one =
            gpu_rta::simulate_batch_openmp(batch, simulation, uniform);
        omp_set_num_threads(4);
        const auto cpu_four =
            gpu_rta::simulate_batch_openmp(batch, simulation, uniform);
        for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
            if (!same(cpu_one[s], cpu_four[s])) {
                std::fprintf(stderr, "OpenMP thread-count mismatch set=%u\n", s);
                return 1;
            }
        }

        for (gpu_rta::SimulatorCudaMapping mapping :
             {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
              gpu_rta::SimulatorCudaMapping::WarpPerSet}) {
            for (std::uint32_t block_size : {128u, 256u, 512u}) {
              for (gpu_rta::SimulatorCudaReduction reduction :
                   {gpu_rta::SimulatorCudaReduction::Cub,
                    gpu_rta::SimulatorCudaReduction::CustomKernel}) {
                const auto gpu = gpu_rta::simulate_batch_cuda(
                    batch, simulation, uniform, mapping,
                    gpu_rta::SimulatorCudaBinning::None, block_size,
                    gpu_rta::SimulatorCudaRng::CounterBased, reduction);
                for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
                    if (!same(cpu_one[s], gpu.sets[s])) {
                        std::fprintf(stderr,
                                     "CUDA block-size mismatch mapping=%d block=%u reduction=%s set=%u\n",
                                     static_cast<int>(mapping), block_size,
                                     gpu_rta::reduction_name(reduction), s);
                        return 1;
                    }
                }
              }
            }
        }

        gpu_rta_test::append_evidence(
            "I5", "sim_cuda_i5", "PASS", 1000, 7, "8",
            "0.80", "CPU threads 1/4; CUDA mappings/block sizes 128/256/512",
            64, "Exact per-set result equality across execution configurations");
        gpu_rta_test::append_evidence(
            "I5", "sim_cuda_i5_reductions", "PASS", 1000, 14, "8",
            "0.80", "CPU threads 1/4; CUDA mappings x block sizes 128/256/512 x CUB/custom reductions",
            64, "Exact per-set result equality including reduction choice");
        std::puts("I5 CPU thread and CUDA block-size matrix: PASS");
        return 0;
    }

    for (double utilization : {0.5, 0.8, 1.0}) {
        config.target_utilization = utilization;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);

        for (const gpu_rta::QuantileTable& table :
             {uniform, lognormal, empirical}) {
            const std::vector<gpu_rta::RtaSetResult> rta =
                gpu_rta::rta_batch(batch);
            const std::vector<gpu_rta::SetSimulationResult> cpu =
                gpu_rta::simulate_batch_openmp(
                    batch, simulation, table);

            for (gpu_rta::SimulatorCudaMapping mapping :
                 {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
                  gpu_rta::SimulatorCudaMapping::WarpPerSet}) {
                gpu_rta::SimulatorCudaOutput gpu =
                    gpu_rta::simulate_batch_cuda(
                        batch, simulation, table, mapping, true);
                gpu_rta::SimulatorCudaOutput repeat =
                    gpu_rta::simulate_batch_cuda(
                        batch, simulation, table, mapping, true);
                gpu_rta::SimulatorCudaOutput custom =
                    gpu_rta::simulate_batch_cuda(
                        batch, simulation, table, mapping,
                        gpu_rta::SimulatorCudaBinning::EventEstimate, 256,
                        gpu_rta::SimulatorCudaRng::CounterBased,
                        gpu_rta::SimulatorCudaReduction::CustomKernel);
                for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
                    if (!same(cpu[s], gpu.sets[s]) ||
                        !same(cpu[s], custom.sets[s]) ||
                        !same(gpu.sets[s], repeat.sets[s])) {
                        std::fprintf(stderr,
                                     "Phase7 mismatch U=%.2f mapping=%d set=%u\n",
                                     utilization,
                                     static_cast<int>(mapping), s);
                        return 1;
                    }
                    if (rta[s].schedulable &&
                        gpu.sets[s].total_misses != 0) {
                        std::fprintf(stderr,
                                     "Phase7 I3 stochastic miss U=%.2f mapping=%d set=%u\n",
                                     utilization,
                                     static_cast<int>(mapping), s);
                        return 1;
                    }
                }
            }
        }
    }

    std::puts("Phase7 I3/I4/I5: PASS (full configured matrix)");
    gpu_rta_test::append_evidence(
        "I3", "sim_cuda_test", "PASS", 100000, 18, "16",
        "0.50;0.80;1.00", "uniform;lognormal;empirical on two mappings", 4,
        "GPU RTA-schedulable sets had zero misses");
    gpu_rta_test::append_evidence(
        "I4", "sim_cuda_test", "PASS", 100000, 18, "16",
        "0.50;0.80;1.00", "uniform;lognormal;empirical on two mappings", 4,
        "Per-set CPU/GPU output equality; all outputs repeated exactly");
    gpu_rta_test::append_evidence(
        "I5", "sim_cuda_repeatability", "PASS", 100000, 18, "16",
        "0.50;0.80;1.00", "uniform;lognormal;empirical", 4,
        "Identical seeded configurations produced identical per-set outputs");
    gpu_rta_test::append_evidence(
        "I4", "sim_cuda_test_reductions", "PASS", 100000, 18, "16",
        "0.50;0.80;1.00",
        "uniform;lognormal;empirical on two mappings; CUB and custom reductions", 4,
        "Per-set CPU/GPU equality with CUB segmented (default) and custom-kernel reductions");
    return 0;
}
