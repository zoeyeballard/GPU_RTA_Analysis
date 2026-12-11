#include "generator.hpp"
#include "phase9_config.hpp"
#include "simulator.hpp"
#include "simulator_openmp.hpp"
#include "simulator_cuda.hpp"

#include <omp.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct NamedTable {
    std::string name;
    gpu_rta::QuantileTable table;
};

std::vector<NamedTable> make_tables(const gpu_rta::Phase9Config& config) {
    return {
        {"uniform",
         gpu_rta::make_uniform_table(
             config.double_value("uniform_beta"))},
        {"lognormal",
         gpu_rta::make_lognormal_table(
             config.double_value("lognormal_mean"),
             config.double_value("lognormal_sigma"))},
        {"empirical",
         gpu_rta::load_empirical_table(
             config.string_value("empirical_path").c_str())},
    };
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string config_path =
            argc > 1 ? argv[1] : "config/phase9.conf";
        const gpu_rta::Phase9Config config(config_path);

        gpu_rta::GeneratorConfig generator;
        generator.seed = config.uint_value("seed");
        generator.num_sets =
            static_cast<std::uint32_t>(config.uint_value("calibration_sets"));
        generator.num_tasks =
            static_cast<std::uint32_t>(config.uint_value("calibration_tasks"));
        generator.target_utilization =
            config.double_value("calibration_utilization");
        generator.period_min =
            static_cast<std::uint32_t>(config.uint_value("period_min"));
        generator.period_max =
            static_cast<std::uint32_t>(config.uint_value("period_max"));
        generator.deadline_mode = gpu_rta::DeadlineMode::Implicit;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(generator);

        gpu_rta::SimulationConfig simulation;
        simulation.mode = gpu_rta::ExecutionMode::Stochastic;
        simulation.seed = generator.seed;
        simulation.trials =
            static_cast<std::uint32_t>(
                config.uint_value("calibration_trials"));
        simulation.horizon_factor =
            static_cast<std::uint32_t>(
                config.uint_value("calibration_horizon_factor"));

        std::ofstream output("results/phase9_calibration.csv");
        if (!output) {
            throw std::runtime_error(
                "unable to create results/phase9_calibration.csv");
        }
        output << "impl,mapping,model,num_sets,trials,n_tasks,utilization,"
                  "wall_ms,h2d_ms,kernel_ms,d2h_ms,sets_per_sec\n";

        omp_set_num_threads(omp_get_max_threads());
        for (const NamedTable& named : make_tables(config)) {
            auto start = Clock::now();
            const auto cpu = gpu_rta::simulate_batch_openmp(
                batch, simulation, named.table);
            (void)cpu;
            const double cpu_ms =
                std::chrono::duration<double, std::milli>(
                    Clock::now() - start).count();
            output << "openmp,set-parallel," << named.name << ','
                   << generator.num_sets << ',' << simulation.trials << ','
                   << generator.num_tasks << ',' << std::fixed
                   << std::setprecision(6) << generator.target_utilization
                   << ',' << cpu_ms << ",0,0,0,"
                   << generator.num_sets * 1000.0 / cpu_ms << '\n';

            for (gpu_rta::SimulatorCudaMapping mapping :
                 {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
                  gpu_rta::SimulatorCudaMapping::WarpPerSet}) {
                start = Clock::now();
                const auto gpu = gpu_rta::simulate_batch_cuda(
                    batch, simulation, named.table, mapping, false);
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - start).count();
                const char* mapping_name =
                    mapping == gpu_rta::SimulatorCudaMapping::ThreadPerTrial
                        ? "thread-per-trial" : "warp-per-set";
                output << "cuda," << mapping_name << ',' << named.name << ','
                       << generator.num_sets << ',' << simulation.trials << ','
                       << generator.num_tasks << ',' << std::fixed
                       << std::setprecision(6) << generator.target_utilization
                       << ',' << wall_ms << ',' << gpu.h2d_ms << ','
                       << gpu.kernel_ms << ',' << gpu.d2h_ms << ','
                       << generator.num_sets * 1000.0 / wall_ms << '\n';
            }
        }
        output.close();
        std::cout << "Wrote results/phase9_calibration.csv\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Phase 9 calibration failed: " << error.what() << '\n';
        return 1;
    }
}
