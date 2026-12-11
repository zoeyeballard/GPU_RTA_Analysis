#pragma once

#include "task_types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace gpu_rta {

enum class ExecutionMode {
    WCET,
    Stochastic,
};

enum class ExecutionModel {
    Uniform,
    Lognormal,
    Empirical,
};

constexpr std::uint32_t QUANTILE_COUNT = 1025;

struct QuantileTable {
    std::array<double, QUANTILE_COUNT> fraction{};
};

struct SimulationConfig {
    ExecutionMode mode = ExecutionMode::WCET;
    ExecutionModel model = ExecutionModel::Uniform;
    std::uint64_t seed = 0x6a09e667f3bcc909ULL;
    std::uint32_t trials = 64;
    std::uint32_t horizon_factor = 10;
};

struct TrialResult {
    std::uint32_t total_jobs = 0;
    std::uint32_t total_misses = 0;
    std::uint32_t event_count = 0;
    std::array<std::uint32_t, MAX_TASKS> first_response{};
    std::array<std::uint32_t, MAX_TASKS> task_misses{};
};

struct SetSimulationResult {
    std::uint32_t total_jobs = 0;
    std::uint32_t total_misses = 0;
    std::uint32_t trials_with_miss = 0;
    std::uint32_t max_event_count = 0;
};

QuantileTable make_uniform_table(double beta);
QuantileTable make_lognormal_table(double mean, double sigma);
QuantileTable load_empirical_table(const char* csv_path);
QuantileTable make_synthetic_empirical_table();
double sample_quantile(const QuantileTable& table, double u);

std::uint32_t quantile_to_actual_time(
    const QuantileTable& table, double u, std::uint32_t wcet);

TrialResult simulate_trial(const TaskSet& set,
                           std::uint32_t set_id,
                           std::uint32_t trial_id,
                           const SimulationConfig& config,
                           const QuantileTable& table,
                           std::uint32_t horizon);

SetSimulationResult simulate_set(const TaskSet& set,
                                 std::uint32_t set_id,
                                 const SimulationConfig& config,
                                 const QuantileTable& table);

SetSimulationResult simulate_batch(const Batch& batch,
                                   const SimulationConfig& config,
                                   const QuantileTable& table);

}  // namespace gpu_rta
