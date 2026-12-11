#include "generator.hpp"
#include "rng.hpp"
#include "simulator.hpp"
#include "simulator_cuda.hpp"
#include "simulator_openmp.hpp"

#include <nvtx3/nvToolsExt.h>
#include <omp.h>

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
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double T90 = 1.6448536269514722;

struct Row {
    std::string implementation;
    std::string mapping;
    std::string binning;
    std::string rng;
    std::string reduction = "NA";
    std::uint32_t threads = 0;
    double api_ms = 0.0;
    double compute_ms = 0.0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double reduce_ms = -1.0;  // < 0: not applicable (CPU rows)
    std::uint64_t total_jobs = 0;
    std::uint64_t total_misses = 0;
};

struct WarpWaste {
    std::uint64_t groups = 0;
    std::vector<double> fractions;
};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
}

std::pair<std::uint64_t, std::uint64_t> totals(
    const std::vector<gpu_rta::SetSimulationResult>& sets) {
    std::uint64_t jobs = 0;
    std::uint64_t misses = 0;
    for (const auto& set : sets) {
        jobs += set.total_jobs;
        misses += set.total_misses;
    }
    return {jobs, misses};
}

void require_parity(
    const std::vector<gpu_rta::SetSimulationResult>& reference,
    const std::vector<gpu_rta::SetSimulationResult>& actual) {
    if (reference.size() != actual.size()) {
        throw std::runtime_error("simulation mapping output size mismatch");
    }
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (reference[i].total_jobs != actual[i].total_jobs ||
            reference[i].total_misses != actual[i].total_misses ||
            reference[i].trials_with_miss !=
                actual[i].trials_with_miss ||
            reference[i].max_event_count !=
                actual[i].max_event_count) {
            throw std::runtime_error(
                "counter-based simulation parity failure at set " +
                std::to_string(i));
        }
    }
}

WarpWaste thread_per_trial_waste(
    const std::vector<std::uint32_t>& events,
    const std::vector<std::uint32_t>& set_order,
    std::uint32_t trials) {
    WarpWaste output;
    std::vector<std::uint32_t> launch_order;
    launch_order.reserve(events.size());
    for (std::uint32_t set : set_order) {
        for (std::uint32_t trial = 0; trial < trials; ++trial) {
            launch_order.push_back(events[
                static_cast<std::size_t>(set) * trials + trial]);
        }
    }
    for (std::size_t begin = 0; begin < launch_order.size(); begin += 32) {
        const std::size_t end =
            std::min(launch_order.size(), begin + 32);
        std::uint32_t maximum = 0;
        std::uint64_t sum = 0;
        for (std::size_t i = begin; i < end; ++i) {
            maximum = std::max(maximum, launch_order[i]);
            sum += launch_order[i];
        }
        if (maximum != 0) {
            output.fractions.push_back(
                1.0 - static_cast<double>(sum) /
                          (static_cast<double>(end - begin) * maximum));
        }
    }
    output.groups = output.fractions.size();
    return output;
}

WarpWaste warp_per_set_waste(
    const std::vector<std::uint32_t>& events,
    const std::vector<std::uint32_t>& set_order,
    std::uint32_t trials) {
    WarpWaste output;
    for (std::uint32_t set : set_order) {
        const std::uint32_t active = std::min<std::uint32_t>(32, trials);
        std::uint32_t maximum = 0;
        std::uint64_t sum = 0;
        for (std::uint32_t lane = 0; lane < active; ++lane) {
            std::uint64_t lane_events = 0;
            for (std::uint32_t trial = lane;
                 trial < trials; trial += 32) {
                lane_events += events[
                    static_cast<std::size_t>(set) * trials + trial];
            }
            maximum = std::max(
                maximum, static_cast<std::uint32_t>(lane_events));
            sum += lane_events;
        }
        if (maximum != 0) {
            output.fractions.push_back(
                1.0 - static_cast<double>(sum) /
                          (static_cast<double>(active) * maximum));
        }
    }
    output.groups = output.fractions.size();
    return output;
}

double quantile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t index = static_cast<std::size_t>(
        std::floor(q * static_cast<double>(values.size() - 1)));
    return values[index];
}

void write_waste(std::ostream& out,
                 const std::string& mapping,
                 const std::string& binning,
                 const std::string& rng,
                 const WarpWaste& waste) {
    const double mean = waste.fractions.empty()
        ? 0.0
        : std::accumulate(waste.fractions.begin(),
                          waste.fractions.end(), 0.0) /
              waste.fractions.size();
    out << mapping << ',' << binning << ',' << rng << ','
        << waste.groups << ',' << std::fixed << std::setprecision(8)
        << mean << ',' << quantile(waste.fractions, 0.5) << ','
        << quantile(waste.fractions, 0.95) << '\n';
}

void write_row(std::ostream& out,
               const Row& row,
               std::uint32_t num_sets,
               std::uint32_t trials,
               std::uint32_t n_tasks,
               double utilization,
               std::uint32_t omp_threads,
               double generation_ms) {
    const double end_to_end_ms = generation_ms + row.api_ms;
    const double miss_rate = row.total_jobs == 0
        ? 0.0
        : static_cast<double>(row.total_misses) / row.total_jobs;
    out << row.implementation << ',' << row.mapping << ',' << row.binning
        << ',' << row.rng << ',' << num_sets << ',' << trials << ','
        << n_tasks << ',' << std::fixed << std::setprecision(6)
        << utilization << ','
        << (row.threads == 0 ? std::string("NA")
                             : std::to_string(row.threads)) << ','
        << generation_ms << ',' << row.api_ms << ',' << row.compute_ms << ','
        << row.h2d_ms << ',' << row.kernel_ms << ',' << row.d2h_ms << ','
        << end_to_end_ms << ','
        << (row.compute_ms > 0.0
                ? num_sets * 1000.0 / row.compute_ms : 0.0)
        << ','
        << (end_to_end_ms > 0.0
                ? num_sets * 1000.0 / end_to_end_ms : 0.0)
        << ',' << num_sets * static_cast<std::uint64_t>(trials) << ','
        << row.total_jobs << ',' << row.total_misses << ','
        << std::setprecision(12) << miss_rate << ',' << row.reduction << ',';
    if (row.reduce_ms < 0.0) {
        out << "NA";
    } else {
        out << std::setprecision(6) << row.reduce_ms;
    }
    out << '\n';
}

Row run_cuda(const gpu_rta::Batch& batch,
             const gpu_rta::SimulationConfig& simulation,
             const gpu_rta::QuantileTable& table,
             gpu_rta::SimulatorCudaMapping mapping,
             gpu_rta::SimulatorCudaBinning binning,
             gpu_rta::SimulatorCudaRng rng,
             gpu_rta::SimulatorCudaReduction reduction,
             gpu_rta::SimulatorCudaOutput& result) {
    Row row;
    row.implementation = "cuda";
    row.mapping = mapping == gpu_rta::SimulatorCudaMapping::ThreadPerTrial
        ? "thread-per-trial" : "warp-per-set";
    row.binning = binning == gpu_rta::SimulatorCudaBinning::None
        ? "none"
        : binning == gpu_rta::SimulatorCudaBinning::EventEstimate
            ? "event-estimate" : "oracle-event-count";
    row.rng = rng == gpu_rta::SimulatorCudaRng::CounterBased
        ? "counter-based" : "curand-philox";
    row.reduction = gpu_rta::reduction_name(reduction);
    // NVTX label lets profile_phase10_ncu.sh select one variant per run.
    const std::string label = "ncu_sim_" + row.mapping + "_" + row.binning +
                              "_" + row.rng + "_" + row.reduction;
    nvtxRangePushA(label.c_str());
    const auto start = Clock::now();
    result = gpu_rta::simulate_batch_cuda(
        batch, simulation, table, mapping, binning, 256, rng, reduction);
    row.api_ms = elapsed_ms(start);
    nvtxRangePop();
    row.compute_ms = result.kernel_ms;
    row.h2d_ms = result.h2d_ms;
    row.kernel_ms = result.kernel_ms;
    row.d2h_ms = result.d2h_ms;
    row.reduce_ms = result.reduce_ms;
    const auto total = totals(result.sets);
    row.total_jobs = total.first;
    row.total_misses = total.second;
    return row;
}

void write_equivalence(
    std::ostream& out,
    const gpu_rta::SimulatorCudaOutput& counter,
    const gpu_rta::SimulatorCudaOutput& philox,
    double margin) {
    if (counter.sets.size() != philox.sets.size() ||
        counter.sets.empty()) {
        throw std::runtime_error(
            "RNG comparison results do not cover the same task sets");
    }
    std::vector<double> differences;
    differences.reserve(counter.sets.size());
    double counter_mean = 0.0;
    double philox_mean = 0.0;
    for (std::size_t i = 0; i < counter.sets.size(); ++i) {
        const auto& a = counter.sets[i];
        const auto& b = philox.sets[i];
        if (a.total_jobs == 0 || b.total_jobs == 0) {
            throw std::runtime_error("RNG comparison produced a jobless set");
        }
        const double a_rate =
            static_cast<double>(a.total_misses) / a.total_jobs;
        const double b_rate =
            static_cast<double>(b.total_misses) / b.total_jobs;
        counter_mean += a_rate;
        philox_mean += b_rate;
        differences.push_back(b_rate - a_rate);
    }
    const double count = static_cast<double>(differences.size());
    counter_mean /= count;
    philox_mean /= count;
    const double difference =
        std::accumulate(differences.begin(), differences.end(), 0.0) /
        count;
    double sum_squared = 0.0;
    for (double value : differences) {
        const double delta = value - difference;
        sum_squared += delta * delta;
    }
    const double standard_error =
        std::sqrt(sum_squared / (count - 1.0) / count);
    const double low = difference - T90 * standard_error;
    const double high = difference + T90 * standard_error;
    const bool equivalent = low > -margin && high < margin;
    out << counter.sets.size() << ",paired-set-mean-rate,0.90,"
        << std::fixed << std::setprecision(8) << margin << ','
        << counter_mean << ',' << philox_mean << ',' << difference << ','
        << low << ',' << high << ',' << (equivalent ? "true" : "false")
        << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::uint32_t num_sets = 10000;
        std::uint32_t trials = 64;
        std::uint32_t n_tasks = 16;
        double utilization = 0.8;
        double equivalence_margin = 1.0e-7;
        std::uint64_t seed = UINT64_C(7640891576956012809);
        std::string output_path = "results/phase10_sim_throughput.csv";
        std::string divergence_path =
            "results/phase10_sim_warp_divergence.csv";
        std::string rng_path = "results/phase10_rng_equivalence.csv";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--sets" && i + 1 < argc) {
                num_sets = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--trials" && i + 1 < argc) {
                trials = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--tasks" && i + 1 < argc) {
                n_tasks = static_cast<std::uint32_t>(
                    std::stoul(argv[++i]));
            } else if (arg == "--utilization" && i + 1 < argc) {
                utilization = std::stod(argv[++i]);
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else if (arg == "--equivalence-margin" && i + 1 < argc) {
                equivalence_margin = std::stod(argv[++i]);
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--divergence-output" && i + 1 < argc) {
                divergence_path = argv[++i];
            } else if (arg == "--rng-output" && i + 1 < argc) {
                rng_path = argv[++i];
            } else {
                throw std::invalid_argument("unknown or incomplete argument: " +
                                            arg);
            }
        }
        if (num_sets < 2 || trials == 0 || n_tasks == 0 ||
            n_tasks > gpu_rta::MAX_TASKS ||
            !(equivalence_margin > 0.0)) {
            throw std::invalid_argument("invalid simulation benchmark config");
        }

        gpu_rta::GeneratorConfig generator;
        generator.seed = seed;
        generator.num_sets = num_sets;
        generator.num_tasks = n_tasks;
        generator.target_utilization = utilization;
        generator.deadline_mode = gpu_rta::DeadlineMode::Constrained;
        const auto generation_start = Clock::now();
        const gpu_rta::Batch batch = gpu_rta::generate_batch(generator);
        const double generation_ms = elapsed_ms(generation_start);

        gpu_rta::SimulationConfig simulation;
        simulation.mode = gpu_rta::ExecutionMode::Stochastic;
        simulation.seed = seed;
        simulation.trials = trials;
        simulation.horizon_factor = 10;
        const gpu_rta::QuantileTable table =
            gpu_rta::make_uniform_table(0.5);
        const std::uint32_t omp_threads =
            static_cast<std::uint32_t>(omp_get_max_threads());

        gpu_rta::GeneratorConfig warm_config = generator;
        warm_config.num_sets = std::min<std::uint32_t>(64, num_sets);
        const gpu_rta::Batch warm_batch =
            gpu_rta::generate_batch(warm_config);
        gpu_rta::simulate_batch_cuda(
            warm_batch, simulation, table,
            gpu_rta::SimulatorCudaMapping::WarpPerSet,
            gpu_rta::SimulatorCudaBinning::None, 256);

        std::ofstream throughput(output_path);
        std::ofstream divergence(divergence_path);
        std::ofstream rng_out(rng_path);
        if (!throughput || !divergence || !rng_out) {
            throw std::runtime_error(
                "unable to create Phase 10 simulation result CSVs");
        }
        throughput
            << "implementation,mapping,binning,rng,num_sets,trials,"
               "n_tasks,utilization,threads,generation_ms,api_wall_ms,"
               "compute_only_ms,h2d_ms,kernel_ms,d2h_ms,end_to_end_ms,"
               "sets_per_sec,trial_sets_per_sec,trial_sets,total_jobs,"
               "total_misses,job_miss_probability,reduction,reduce_ms\n";
        divergence
            << "mapping,binning,rng,warp_groups,"
               "mean_event_work_waste_fraction,"
               "median_event_work_waste_fraction,"
               "p95_event_work_waste_fraction\n";
        rng_out
            << "num_sets,comparison,confidence_level,equivalence_margin,"
               "counter_mean_set_miss_probability,"
               "philox_mean_set_miss_probability,philox_minus_counter,"
               "difference_ci_low,difference_ci_high,equivalent\n";

        std::vector<Row> rows;
        omp_set_num_threads(1);
        Row serial;
        serial.implementation = "serial";
        serial.mapping = "set-parallel";
        serial.binning = "none";
        serial.rng = "counter-based";
        serial.threads = 1;
        auto start = Clock::now();
        const auto serial_result =
            gpu_rta::simulate_batch(batch, simulation, table);
        serial.api_ms = elapsed_ms(start);
        serial.compute_ms = serial.api_ms;
        serial.total_jobs = serial_result.total_jobs;
        serial.total_misses = serial_result.total_misses;
        rows.push_back(serial);

        omp_set_num_threads(static_cast<int>(omp_threads));
        Row openmp;
        openmp.implementation = "openmp";
        openmp.mapping = "set-parallel";
        openmp.binning = "none";
        openmp.rng = "counter-based";
        start = Clock::now();
        const auto openmp_result =
            gpu_rta::simulate_batch_openmp(batch, simulation, table);
        openmp.api_ms = elapsed_ms(start);
        openmp.compute_ms = openmp.api_ms;
        openmp.threads = omp_threads;
        const auto openmp_totals = totals(openmp_result);
        openmp.total_jobs = openmp_totals.first;
        openmp.total_misses = openmp_totals.second;
        if (openmp.total_jobs != serial.total_jobs ||
            openmp.total_misses != serial.total_misses) {
            throw std::runtime_error(
                "serial/OpenMP simulation aggregate mismatch");
        }
        rows.push_back(openmp);

        const std::vector<std::pair<
            gpu_rta::SimulatorCudaMapping,
            gpu_rta::SimulatorCudaBinning>> variants{
            {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
             gpu_rta::SimulatorCudaBinning::None},
            {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
             gpu_rta::SimulatorCudaBinning::EventEstimate},
            {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
             gpu_rta::SimulatorCudaBinning::OracleEventCount},
            {gpu_rta::SimulatorCudaMapping::WarpPerSet,
             gpu_rta::SimulatorCudaBinning::None},
            {gpu_rta::SimulatorCudaMapping::WarpPerSet,
             gpu_rta::SimulatorCudaBinning::EventEstimate},
            {gpu_rta::SimulatorCudaMapping::WarpPerSet,
             gpu_rta::SimulatorCudaBinning::OracleEventCount}};
        gpu_rta::SimulatorCudaOutput counter_warp;
        gpu_rta::SimulatorCudaOutput counter_thread;
        for (const auto& variant : variants) {
            gpu_rta::SimulatorCudaOutput result;
            Row row = run_cuda(
                batch, simulation, table, variant.first, variant.second,
                gpu_rta::SimulatorCudaRng::CounterBased,
                gpu_rta::SimulatorCudaReduction::Cub, result);
            if (variant.first ==
                    gpu_rta::SimulatorCudaMapping::WarpPerSet &&
                variant.second == gpu_rta::SimulatorCudaBinning::None) {
                counter_warp = result;
            } else if (variant.first ==
                           gpu_rta::SimulatorCudaMapping::ThreadPerTrial &&
                       variant.second ==
                           gpu_rta::SimulatorCudaBinning::None) {
                counter_thread = result;
            }
            if (row.total_jobs != serial.total_jobs ||
                row.total_misses != serial.total_misses) {
                throw std::runtime_error(
                    "CPU/CUDA counter-based simulation aggregate mismatch");
            }
            if (variant.first ==
                gpu_rta::SimulatorCudaMapping::ThreadPerTrial) {
                require_parity(
                    variant.second == gpu_rta::SimulatorCudaBinning::None
                        ? openmp_result : counter_thread.sets,
                    result.sets);
            } else {
                require_parity(
                    variant.second == gpu_rta::SimulatorCudaBinning::None
                        ? counter_thread.sets : counter_warp.sets,
                    result.sets);
            }
            const WarpWaste waste =
                variant.first ==
                        gpu_rta::SimulatorCudaMapping::ThreadPerTrial
                    ? thread_per_trial_waste(
                          result.event_counts, result.set_order, trials)
                    : warp_per_set_waste(
                          result.event_counts, result.set_order, trials);
            write_waste(
                divergence, row.mapping, row.binning, row.rng, waste);
            rows.push_back(row);
        }

        // Same unbinned workloads with the original custom reduction kernel,
        // for the CUB-vs-custom comparison. Event counts are identical, so
        // no extra divergence rows are written.
        for (gpu_rta::SimulatorCudaMapping mapping :
             {gpu_rta::SimulatorCudaMapping::ThreadPerTrial,
              gpu_rta::SimulatorCudaMapping::WarpPerSet}) {
            gpu_rta::SimulatorCudaOutput result;
            Row row = run_cuda(
                batch, simulation, table, mapping,
                gpu_rta::SimulatorCudaBinning::None,
                gpu_rta::SimulatorCudaRng::CounterBased,
                gpu_rta::SimulatorCudaReduction::CustomKernel, result);
            require_parity(openmp_result, result.sets);
            rows.push_back(row);
        }

        gpu_rta::SimulatorCudaOutput philox_result;
        Row philox = run_cuda(
            batch, simulation, table,
            gpu_rta::SimulatorCudaMapping::WarpPerSet,
            gpu_rta::SimulatorCudaBinning::None,
            gpu_rta::SimulatorCudaRng::CuRandPhilox,
            gpu_rta::SimulatorCudaReduction::Cub, philox_result);
        const WarpWaste philox_waste =
            warp_per_set_waste(
                philox_result.event_counts, philox_result.set_order, trials);
        write_waste(divergence, philox.mapping, philox.binning, philox.rng,
                    philox_waste);
        rows.push_back(philox);
        write_equivalence(
            rng_out, counter_warp, philox_result, equivalence_margin);

        for (const Row& row : rows) {
            write_row(throughput, row, num_sets, trials, n_tasks,
                      utilization, omp_threads, generation_ms);
        }
        std::cout << "Wrote " << output_path
                  << ", " << divergence_path << ", and " << rng_path
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Phase 10 simulation benchmark failed: "
                  << error.what() << '\n';
        return 1;
    }
}
