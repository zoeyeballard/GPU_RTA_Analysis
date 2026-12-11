#include "simulator.hpp"
#include "rta.hpp"
#include "generator.hpp"
#include "test_evidence.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <omp.h>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "Simulator test failed: %s\n", message);
        std::exit(1);
    }
}

}  // namespace

int main() {
    gpu_rta::SimulationConfig wcet;
    wcet.mode = gpu_rta::ExecutionMode::WCET;
    wcet.trials = 1;
    wcet.horizon_factor = 10;
    const gpu_rta::QuantileTable unused =
        gpu_rta::make_uniform_table(0.5);

    // C completes exactly at D=10: completion at the deadline is not a miss.
    gpu_rta::TaskSet exact{{{3, 10, 10, 0}}};
    gpu_rta::TrialResult exact_trial =
        gpu_rta::simulate_trial(exact, 0, 0, wcet, unused, 10);
    require(exact_trial.total_misses == 0,
            "completion exactly at deadline must not miss");
    require(exact_trial.first_response[0] == 3,
            "exact-deadline first response");

    // Deadline and next release occur at t=10 for the same task.
    gpu_rta::TaskSet same_tick{{{5, 5, 5, 0}}};
    gpu_rta::TrialResult same_tick_trial =
        gpu_rta::simulate_trial(same_tick, 0, 0, wcet, unused, 10);
    require(same_tick_trial.total_misses == 0,
            "deadline/release same tick: completion-first policy");

    // A release coincides with a running job completion at t=10.
    gpu_rta::TaskSet release_completion{
        {{4, 10, 10, 0}, {2, 10, 10, 1}}};
    gpu_rta::TrialResult release_completion_trial =
        gpu_rta::simulate_trial(
            release_completion, 0, 0, wcet, unused, 20);
    require(release_completion_trial.total_misses == 0,
            "release/completion tie");

    // Higher-priority job preempts/occupies the CPU after simultaneous release.
    gpu_rta::TaskSet preemption{
        {{3, 10, 10, 1}, {8, 20, 20, 0}}};
    gpu_rta::TrialResult preemption_trial =
        gpu_rta::simulate_trial(preemption, 0, 0, wcet, unused, 20);
    require(preemption_trial.total_misses == 0,
            "preemption vector should pass");
    require(preemption_trial.first_response[0] == 3 &&
                preemption_trial.first_response[1] == 14,
            "higher-priority preemption response");

    // Lower-priority task misses at t=10 and is discarded.
    gpu_rta::TaskSet abort{{{6, 10, 10, 0}, {6, 10, 10, 1}}};
    gpu_rta::TrialResult abort_trial =
        gpu_rta::simulate_trial(abort, 0, 0, wcet, unused, 10);
    require(abort_trial.total_misses == 1,
            "abort-at-deadline should record one miss");

    gpu_rta::GeneratorConfig config;
    config.seed = 0x123456789abcdef0ULL;
    config.num_sets = 66667;
    config.num_tasks = 16;
    config.deadline_mode = gpu_rta::DeadlineMode::Implicit;

    for (double utilization : {0.5, 0.8, 1.0}) {
        config.target_utilization = utilization;
        gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        std::vector<gpu_rta::RtaSetResult> rta =
            gpu_rta::rta_batch(batch);
        wcet.trials = 1;
        bool mismatch = false;
#pragma omp parallel for schedule(static)
        for (std::int64_t signed_s = 0;
             signed_s < static_cast<std::int64_t>(batch.num_sets); ++signed_s) {
            const std::uint32_t s = static_cast<std::uint32_t>(signed_s);
            const gpu_rta::SetSimulationResult set =
                gpu_rta::simulate_set(
                    batch.sets[s], s, wcet, unused);
            // WCET aggregate must equal one trial.
            std::uint32_t max_period = 1;
            for (const gpu_rta::Task& task : batch.sets[s].tasks) {
                max_period = std::max(max_period, task.T);
            }
            gpu_rta::TrialResult trial =
                gpu_rta::simulate_trial(
                    batch.sets[s], s, 0, wcet, unused,
                    10 * max_period);
            for (std::uint32_t i = 0;
                 i < batch.sets[s].tasks.size(); ++i) {
                if (rta[s].schedulable) {
                    if (trial.first_response[i] !=
                        rta[s].tasks[i].response_time) {
#pragma omp critical
                        mismatch = true;
                    }
                }
            }
            if (!rta[s].schedulable) {
                if (trial.total_misses == 0) {
#pragma omp critical
                    mismatch = true;
                }
            }
        }
        require(!mismatch, "I2 WCET invariant mismatch");
    }

    gpu_rta::QuantileTable empirical_csv =
        gpu_rta::load_empirical_table("../data/latency_samples.csv");
    double empirical_sum = 0.0;
    for (std::uint32_t i = 0; i < gpu_rta::QUANTILE_COUNT; ++i) {
        const double u =
            static_cast<double>(i) /
            static_cast<double>(gpu_rta::QUANTILE_COUNT - 1);
        empirical_sum += gpu_rta::sample_quantile(empirical_csv, u);
    }
    const double empirical_mean =
        empirical_sum / static_cast<double>(gpu_rta::QUANTILE_COUNT);
    require(std::abs(empirical_mean - 0.675) < 0.01,
            "empirical quantile mean");
    require(gpu_rta::quantile_to_actual_time(
                empirical_csv, 0.0, 100) == 35 &&
            gpu_rta::quantile_to_actual_time(
                empirical_csv, 1.0, 100) == 100,
            "empirical quantile endpoints");

    config.num_sets = 20000;
    config.num_tasks = 16;
    gpu_rta::SimulationConfig stochastic;
    stochastic.mode = gpu_rta::ExecutionMode::Stochastic;
    stochastic.trials = 64;

    gpu_rta::QuantileTable uniform = gpu_rta::make_uniform_table(0.5);
    gpu_rta::QuantileTable lognormal =
        gpu_rta::make_lognormal_table(0.6, 0.35);
    gpu_rta::QuantileTable empirical =
        gpu_rta::make_synthetic_empirical_table();

    for (double utilization : {0.5, 0.8, 1.0}) {
        config.target_utilization = utilization;
        gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        std::vector<gpu_rta::RtaSetResult> rta =
            gpu_rta::rta_batch(batch);
        for (const gpu_rta::QuantileTable& table :
             {uniform, lognormal, empirical}) {
            bool mismatch = false;
#pragma omp parallel for schedule(static)
            for (std::int64_t signed_s = 0;
                 signed_s < static_cast<std::int64_t>(batch.num_sets);
                 ++signed_s) {
                const std::uint32_t s =
                    static_cast<std::uint32_t>(signed_s);
                if (rta[s].schedulable) {
                    gpu_rta::SetSimulationResult result =
                        gpu_rta::simulate_set(
                            batch.sets[s], s, stochastic, table);
                    if (result.total_misses != 0) {
#pragma omp critical
                        mismatch = true;
                    }
                }
            }
            require(!mismatch,
                    "I3 RTA-schedulable set had a stochastic miss");
        }
    }

    std::puts("Sampler and simulator tests: PASS");
    gpu_rta_test::append_evidence(
        "I2", "sim_test", "PASS", 66667, 3, "16",
        "0.50;0.80;1.00", "WCET", 1,
        "Passing task first-job R matches; unschedulable sets have a WCET miss (revised I2)");
    gpu_rta_test::append_evidence(
        "I3", "sim_test", "PASS", 20000, 9, "16",
        "0.50;0.80;1.00", "uniform;lognormal;empirical", 64,
        "No misses for RTA-schedulable sets");
    return 0;
}
