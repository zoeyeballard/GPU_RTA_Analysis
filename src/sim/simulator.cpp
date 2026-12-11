#include "simulator.hpp"

#include "rng.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace gpu_rta {

namespace {

// rng_key purpose for job execution times; 1-3 are used by the generator.
constexpr std::uint32_t PURPOSE_JOB_TIME = 4;

double clamp01(double value) {
    return std::max(0.0, std::min(1.0, value));
}

// Tasks are stored in priority order, so the first task with work left is
// the one fixed-priority scheduling runs.
std::uint32_t highest_ready(const std::array<std::uint32_t, MAX_TASKS>& remaining,
                            std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i) {
        if (remaining[i] != 0) {
            return i;
        }
    }
    return INVALID_TASK;
}

std::uint32_t earliest_deadline(
    const std::array<std::uint32_t, MAX_TASKS>& remaining,
    const std::array<std::uint32_t, MAX_TASKS>& deadline,
    std::uint32_t count) {
    std::uint32_t earliest = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t i = 0; i < count; ++i) {
        if (remaining[i] != 0) {
            earliest = std::min(earliest, deadline[i]);
        }
    }
    return earliest;
}

}  // namespace

// A quantile table describes an execution-time distribution as QUANTILE_COUNT
// evenly spaced quantiles of "actual time / WCET". Entry k is the fraction
// below which k/(QUANTILE_COUNT-1) of jobs fall. Sampling a uniform u and
// reading the table at u is inverse-CDF sampling, and the same flat array
// works for every distribution on both CPU and GPU.
// Uniform model: fractions spread evenly from beta up to 1.
QuantileTable make_uniform_table(double beta) {
    if (!(beta >= 0.0 && beta < 1.0)) {
        throw std::invalid_argument("uniform beta must be in [0,1)");
    }
    QuantileTable table;
    for (std::uint32_t i = 0; i < QUANTILE_COUNT; ++i) {
        const double u =
            static_cast<double>(i) / static_cast<double>(QUANTILE_COUNT - 1);
        table.fraction[i] = beta + (1.0 - beta) * u;
    }
    return table;
}

QuantileTable make_lognormal_table(double mean, double sigma) {
    if (!(mean > 0.0 && mean <= 1.0) || !(sigma > 0.0)) {
        throw std::invalid_argument("invalid lognormal parameters");
    }
    QuantileTable table;
    // Lognormal model. Choosing mu = ln(mean) - sigma^2/2 makes the
    // distribution's mean equal `mean`. z is the standard-normal quantile for
    // u, from the Abramowitz-Stegun rational approximation below, and the
    // fraction is capped at 1 because a job never runs longer than its WCET.
    const double mu = std::log(mean) - 0.5 * sigma * sigma;
    constexpr double pi = 3.14159265358979323846;
    for (std::uint32_t i = 0; i < QUANTILE_COUNT; ++i) {
        const double u =
            static_cast<double>(i) / static_cast<double>(QUANTILE_COUNT - 1);
        const double clamped_u = clamp01(u);
        double z = 0.0;
        if (clamped_u == 0.0) {
            z = -8.0;
        } else if (clamped_u == 1.0) {
            z = 8.0;
        } else {
            double t =
                std::sqrt(-2.0 * std::log(clamped_u));
            z = -t +
                (2.515517 + 0.802853 * t + 0.010328 * t * t) /
                    (1.0 + 1.432788 * t + 0.189269 * t * t +
                     0.001308 * t * t * t);
            if (clamped_u > 0.5) {
                z = -z;
            }
        }
        const double fraction =
            std::exp(mu + sigma * z);
        table.fraction[i] =
            std::max(std::numeric_limits<double>::epsilon(),
                     std::min(1.0, fraction));
    }
    (void)pi;
    return table;
}

// Empirical model: read measured latencies (first CSV column), scale them so
// the largest sample is the WCET (fraction 1), sort them, and read off the
// table quantiles by linear interpolation between neighbouring samples.
QuantileTable load_empirical_table(const char* csv_path) {
    std::ifstream input(csv_path);
    if (!input) {
        throw std::runtime_error("unable to open empirical latency CSV");
    }
    std::vector<double> samples;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        std::size_t comma = line.find(',');
        if (comma != std::string::npos) {
            line = line.substr(0, comma);
        }
        samples.push_back(std::stod(line));
    }
    if (samples.empty()) {
        throw std::runtime_error("empirical latency CSV is empty");
    }
    double maximum = *std::max_element(samples.begin(), samples.end());
    if (!(maximum > 0.0)) {
        throw std::runtime_error("empirical latency maximum must be positive");
    }
    for (double& sample : samples) {
        sample = clamp01(sample / maximum);
        sample = std::max(sample,
                          std::numeric_limits<double>::epsilon());
    }
    std::sort(samples.begin(), samples.end());

    QuantileTable table;
    for (std::uint32_t i = 0; i < QUANTILE_COUNT; ++i) {
        const double u =
            static_cast<double>(i) / static_cast<double>(QUANTILE_COUNT - 1);
        const double position = u * static_cast<double>(samples.size() - 1);
        const std::size_t lower =
            static_cast<std::size_t>(std::floor(position));
        const std::size_t upper =
            static_cast<std::size_t>(std::ceil(position));
        const double blend = position - lower;
        table.fraction[i] =
            samples[lower] * (1.0 - blend) + samples[upper] * blend;
    }
    return table;
}

// Stand-in for the empirical model while no measured latency file exists
// (see OUTSTANDING.md item 7): a straight line from 0.35 to 1.0 of WCET.
QuantileTable make_synthetic_empirical_table() {
    QuantileTable table;
    for (std::uint32_t i = 0; i < QUANTILE_COUNT; ++i) {
        const double u =
            static_cast<double>(i) / static_cast<double>(QUANTILE_COUNT - 1);
        table.fraction[i] =
            std::max(std::numeric_limits<double>::epsilon(),
                     std::min(1.0, 0.35 + 0.65 * u));
    }
    return table;
}

// Example with QUANTILE_COUNT = 1025: u = 0.3 gives position 0.3 * 1024 =
// 307.2, so we return 0.8 * fraction[307] + 0.2 * fraction[308].
double sample_quantile(const QuantileTable& table, double u) {
    const double clamped = clamp01(u);
    const double position =
        clamped * static_cast<double>(QUANTILE_COUNT - 1);
    const std::size_t lower =
        static_cast<std::size_t>(std::floor(position));
    const std::size_t upper =
        static_cast<std::size_t>(std::ceil(position));
    const double blend = position - lower;
    return table.fraction[lower] * (1.0 - blend) +
           table.fraction[upper] * blend;
}

// Turns the sampled fraction into whole time units, at least 1 and at most
// the WCET, so a job never takes zero time and never exceeds its bound.
std::uint32_t quantile_to_actual_time(
    const QuantileTable& table, double u, std::uint32_t wcet) {
    const double fraction = sample_quantile(table, u);
    const double scaled = std::round(fraction * wcet);
    std::uint32_t actual =
        static_cast<std::uint32_t>(std::max(1.0, scaled));
    actual = std::min(actual, wcet);
    return actual;
}

TrialResult simulate_trial(const TaskSet& set,
                           std::uint32_t set_id,
                           std::uint32_t trial_id,
                           const SimulationConfig& config,
                           const QuantileTable& table,
                           std::uint32_t horizon) {
    // A discrete-event simulation of one trial of one set under preemptive
    // fixed priority. remaining[i] is the work left in task i's current job
    // (0 = no pending job), next_release[i] its next release time, and
    // deadline[i] the absolute deadline of its pending job. Each pass of the
    // loop below handles one event time.
    // 1. Initialize private per-trial state.
    TrialResult result;
    std::array<std::uint32_t, MAX_TASKS> remaining{};
    std::array<std::uint32_t, MAX_TASKS> next_release{};
    std::array<std::uint32_t, MAX_TASKS> deadline{};
    std::array<bool, MAX_TASKS> first_started{};
    std::array<std::uint32_t, MAX_TASKS> first_release{};
    for (std::uint32_t i = 0; i < set.tasks.size(); ++i) {
        next_release[i] = 0;
        deadline[i] = 0;
    }

    std::uint32_t running = INVALID_TASK;
    std::uint32_t running_completion = 0;
    std::uint32_t time = 0;
    std::uint32_t previous_time = 0;
    std::uint32_t job_id[MAX_TASKS] = {};

    for (;;) {
        // 2. Advance the running job by the elapsed event-time interval, and
        //    retire it if its completion time is now.
        ++result.event_count;

        if (running != INVALID_TASK && time > previous_time) {
            const std::uint32_t elapsed = time - previous_time;
            if (elapsed >= remaining[running]) {
                remaining[running] = 0;
            } else {
                remaining[running] -= elapsed;
            }
        }
        previous_time = time;

        if (running != INVALID_TASK &&
            running_completion == time) {
            if (first_started[running] &&
                result.first_response[running] == 0) {
                result.first_response[running] =
                    time - first_release[running];
            }
            remaining[running] = 0;
            running = INVALID_TASK;
            running_completion = 0;
        }

        const std::uint32_t deadline_event =
            earliest_deadline(remaining, deadline, set.tasks.size());
        // 3. Before accepting releases, remove jobs that have reached deadline.
        //    A job still unfinished at its deadline counts as one miss and is
        //    aborted, so a late job never delays the next one.
        if (deadline_event <= time) {
            for (std::uint32_t i = 0; i < set.tasks.size(); ++i) {
                if (remaining[i] != 0 && deadline[i] <= time) {
                    ++result.total_misses;
                    ++result.task_misses[i];
                    if (running == i) {
                        running = INVALID_TASK;
                        running_completion = 0;
                    }
                    remaining[i] = 0;
                }
            }
        }

        for (std::uint32_t i = 0; i < set.tasks.size(); ++i) {
            while (next_release[i] <= time && next_release[i] < horizon) {
                // 4. Release due jobs and draw an execution time if stochastic.
                ++result.total_jobs;
                std::uint32_t actual = set.tasks[i].C;
                if (config.mode == ExecutionMode::Stochastic) {
                    const double u = rng_uniform(
                        config.seed, set_id, trial_id, i, job_id[i],
                        PURPOSE_JOB_TIME, 0);
                    actual = quantile_to_actual_time(
                        table, u, set.tasks[i].C);
                }
                // With D <= T (every generator mode), the previous job's
                // deadline is at or before this release, so step 3 has
                // already retired or aborted it and remaining[i] is 0 here.
                if (remaining[i] == 0) {
                    remaining[i] = actual;
                    deadline[i] =
                        next_release[i] + set.tasks[i].D;
                    if (!first_started[i]) {
                        first_started[i] = true;
                        first_release[i] = next_release[i];
                    }
                }
                ++job_id[i];
                if (set.tasks[i].T != 0 &&
                    next_release[i] <=
                        std::numeric_limits<std::uint32_t>::max() -
                            set.tasks[i].T) {
                    next_release[i] += set.tasks[i].T;
                } else {
                    next_release[i] = horizon;
                }
            }
        }

        running = highest_ready(remaining, set.tasks.size());
        // 5. Choose the highest-priority ready job; here task index 0 wins.
        if (running != INVALID_TASK) {
            running_completion = time + remaining[running];
        } else {
            running_completion = 0;
        }

        if (time >= horizon) {
            break;
        }

        std::uint32_t next = horizon;
        // 6. Jump to the next relevant event instead of ticking each time unit.
        //    Nothing can change between events, so the next one is the
        //    earliest of: any release, the running job's completion, or any
        //    pending deadline. Example: releases at 10 and 12, completion at
        //    7, deadline at 9 -> next = 7.
        for (std::uint32_t i = 0; i < set.tasks.size(); ++i) {
            if (next_release[i] < next) {
                next = next_release[i];
            }
        }
        if (running != INVALID_TASK &&
            running_completion < next) {
            next = running_completion;
        }
        const std::uint32_t deadline_event2 =
            earliest_deadline(remaining, deadline, set.tasks.size());
        if (deadline_event2 < next) {
            next = deadline_event2;
        }
        if (next <= time) {
            break;
        }
        time = next;
    }

    return result;
}

SetSimulationResult simulate_set(const TaskSet& set,
                                 std::uint32_t set_id,
                                 const SimulationConfig& config,
                                 const QuantileTable& table) {
    SetSimulationResult result;
    std::uint32_t max_period = 1;
    for (const Task& task : set.tasks) {
        max_period = std::max(max_period, task.T);
    }
    // The simulated window is horizon_factor longest periods, so even the
    // slowest task releases horizon_factor jobs per trial.
    const std::uint64_t horizon64 =
        static_cast<std::uint64_t>(config.horizon_factor) * max_period;
    const std::uint32_t horizon =
        horizon64 > std::numeric_limits<std::uint32_t>::max()
            ? std::numeric_limits<std::uint32_t>::max()
            : static_cast<std::uint32_t>(horizon64);

    for (std::uint32_t trial = 0; trial < config.trials; ++trial) {
        TrialResult trial_result =
            simulate_trial(set, set_id, trial, config, table, horizon);
        result.total_jobs += trial_result.total_jobs;
        result.total_misses += trial_result.total_misses;
        if (trial_result.total_misses != 0) {
            ++result.trials_with_miss;
        }
        result.max_event_count =
            std::max(result.max_event_count, trial_result.event_count);
    }
    return result;
}

SetSimulationResult simulate_batch(const Batch& batch,
                                   const SimulationConfig& config,
                                   const QuantileTable& table) {
    SetSimulationResult aggregate;
    aggregate.trials_with_miss = 0;
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        const SetSimulationResult set =
            simulate_set(batch.sets[s], s, config, table);
        aggregate.total_jobs += set.total_jobs;
        aggregate.total_misses += set.total_misses;
        aggregate.trials_with_miss += set.trials_with_miss;
        aggregate.max_event_count =
            std::max(aggregate.max_event_count, set.max_event_count);
    }
    return aggregate;
}

}  // namespace gpu_rta
