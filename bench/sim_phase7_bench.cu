#include "generator.hpp"
#include "simulator.hpp"
#include "simulator_openmp.hpp"
#include "simulator_cuda.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

int main() {
    gpu_rta::GeneratorConfig config;
    config.num_sets = 100000;
    config.num_tasks = 16;
    config.target_utilization = 0.8;
    config.deadline_mode = gpu_rta::DeadlineMode::Constrained;
    const gpu_rta::Batch batch = gpu_rta::generate_batch(config);

    gpu_rta::QuantileTable table =
        gpu_rta::make_uniform_table(0.5);
    gpu_rta::SimulationConfig simulation;
    simulation.mode = gpu_rta::ExecutionMode::Stochastic;
    simulation.trials = 64;

    std::ofstream out("results/sim_phase7_bench.csv");
    out << "impl,mapping,binning,num_sets,trials,n_tasks,utilization,"
           "h2d_ms,kernel_ms,d2h_ms,total_ms,sets_per_sec\n";

    auto start = std::chrono::steady_clock::now();
    const std::vector<gpu_rta::SetSimulationResult> omp =
        gpu_rta::simulate_batch_openmp(batch, simulation, table);
    auto end = std::chrono::steady_clock::now();
    double omp_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    out << "openmp,set-parallel,none," << batch.num_sets << ','
        << simulation.trials << ',' << config.num_tasks << ','
        << std::fixed << std::setprecision(6)
        << config.target_utilization << ",0,0,0,"
        << omp_ms << ',' << batch.num_sets * 1000.0 / omp_ms << '\n';

    for (gpu_rta::SimulatorCudaMapping mapping :
         {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
          gpu_rta::SimulatorCudaMapping::WarpPerSet}) {
        for (bool binning : {false, true}) {
            gpu_rta::SimulatorCudaOutput result =
                gpu_rta::simulate_batch_cuda(
                    batch, simulation, table, mapping, binning);
            const double total =
                result.h2d_ms + result.kernel_ms + result.d2h_ms;
            const char* mapping_name =
                mapping == gpu_rta::SimulatorCudaMapping::ThreadPerTrial
                    ? "thread-per-trial"
                    : "warp-per-set";
            out << "cuda," << mapping_name << ','
                << (binning ? "event-estimate" : "none") << ','
                << batch.num_sets << ',' << simulation.trials << ','
                << config.num_tasks << ',' << std::fixed
                << std::setprecision(6) << config.target_utilization
                << ',' << result.h2d_ms << ',' << result.kernel_ms << ','
                << result.d2h_ms << ',' << total << ','
                << batch.num_sets * 1000.0 / total << '\n';
        }
    }
    out.close();
    std::ofstream hist("results/sim_phase7_event_histogram.csv");
    hist << "mapping,binning,event_count,thread_count\n";
    for (gpu_rta::SimulatorCudaMapping mapping :
         {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
          gpu_rta::SimulatorCudaMapping::WarpPerSet}) {
        for (bool binning : {false, true}) {
            gpu_rta::SimulatorCudaOutput result =
                gpu_rta::simulate_batch_cuda(
                    batch, simulation, table, mapping, binning);
            std::vector<std::uint32_t> histogram(
                100000, 0);
            for (std::uint32_t count : result.event_counts) {
                if (count < histogram.size()) {
                    ++histogram[count];
                }
            }
            const char* mapping_name =
                mapping == gpu_rta::SimulatorCudaMapping::ThreadPerTrial
                    ? "thread-per-trial"
                    : "warp-per-set";
            for (std::size_t i = 0; i < histogram.size(); ++i) {
                if (histogram[i] != 0) {
                    hist << mapping_name << ','
                         << (binning ? "event-estimate" : "none")
                         << ',' << i << ',' << histogram[i] << '\n';
                }
            }
        }
    }
    hist.close();
    std::cout << "Wrote results/sim_phase7_bench.csv\n";
    return 0;
}
