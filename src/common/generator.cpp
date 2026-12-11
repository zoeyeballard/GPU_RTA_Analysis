#include "generator.hpp"

#include "rng.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gpu_rta {

namespace {

constexpr std::uint32_t PURPOSE_PERIOD = 1;
constexpr std::uint32_t PURPOSE_UTILIZATION = 2;
constexpr std::uint32_t PURPOSE_DEADLINE = 3;

double clamp_uniform(double value) {
    if (value <= 0.0) {
        return 0.000000000001;
    }
    if (value >= 1.0) {
        return 0.999999999999;
    }
    return value;
}

std::uint32_t generate_period(const GeneratorConfig& config, std::uint32_t set_id,
                              std::uint32_t task_id, std::uint64_t counter) {
    const double u = rng_uniform(config.seed, set_id, 0, task_id, 0,
                                 PURPOSE_PERIOD, counter);
    if (config.period_mode == PeriodMode::LogUniform) {
        const double log_min = std::log(static_cast<double>(config.period_min));
        const double log_max = std::log(static_cast<double>(config.period_max));
        const double period = std::exp(log_min + u * (log_max - log_min));
        const std::uint32_t rounded =
            static_cast<std::uint32_t>(std::llround(period));
        return std::max(config.period_min, std::min(config.period_max, rounded));
    }

    const std::uint32_t exponent_max =
        static_cast<std::uint32_t>(std::floor(
            std::log2(static_cast<double>(config.period_max) / config.period_min)));
    const std::uint32_t exponent =
        static_cast<std::uint32_t>(u * (exponent_max + 1));
    const std::uint32_t limited_exponent =
        std::min(exponent, exponent_max);
    const std::uint64_t candidate =
        static_cast<std::uint64_t>(config.period_min) << limited_exponent;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(candidate, config.period_max));
}

}  // namespace

Batch generate_batch(const GeneratorConfig& config) {
    if (config.num_tasks == 0 || config.num_tasks > MAX_TASKS) {
        throw std::invalid_argument("num_tasks must be in [1, MAX_TASKS]");
    }
    if (config.period_min == 0 || config.period_min > config.period_max) {
        throw std::invalid_argument("invalid period range");
    }
    if (!(config.target_utilization >= 0.0)) {
        throw std::invalid_argument("target_utilization must be finite and nonnegative");
    }

    Batch batch;
    batch.num_sets = config.num_sets;
    batch.n.assign(config.num_sets, config.num_tasks);
    batch.target_utilization.assign(config.num_sets, config.target_utilization);
    batch.target_utilization_milliqunits.assign(
        config.num_sets,
        static_cast<std::uint32_t>(std::llround(config.target_utilization * 1000.0)));
    batch.actual_utilization.assign(config.num_sets, 0.0);
    batch.sets.resize(config.num_sets);

    // The sets are independent: OpenMP gives each thread its own set index
    // and writes utilization/tasks only into that set's vector.
#pragma omp parallel for schedule(static)
    for (std::int64_t signed_set = 0;
         signed_set < static_cast<std::int64_t>(config.num_sets); ++signed_set) {
        const std::uint32_t set_id = static_cast<std::uint32_t>(signed_set);
        std::vector<double> utilization(config.num_tasks, 0.0);

        double sum = config.target_utilization;
        for (std::uint32_t i = config.num_tasks; i > 1; --i) {
            const std::uint32_t index = i - 1;
            const double u = clamp_uniform(
                rng_uniform(config.seed, set_id, 0, index, 0,
                            PURPOSE_UTILIZATION, 0));
            const double next = sum * std::pow(u, 1.0 / static_cast<double>(i));
            utilization[index] = sum - next;
            sum = next;
        }
        utilization[0] = sum;

        std::vector<Task> tasks;
        tasks.reserve(config.num_tasks);
        double actual = 0.0;
        for (std::uint32_t i = 0; i < config.num_tasks; ++i) {
            const std::uint32_t T =
                generate_period(config, set_id, i, 0);
            const double scaled = utilization[i] * static_cast<double>(T);
            std::uint32_t C =
                static_cast<std::uint32_t>(std::max(1.0, std::round(scaled)));
            C = std::min(C, T);

            std::uint32_t D = T;
            if (config.deadline_mode == DeadlineMode::Constrained) {
                const std::uint32_t half = (T + 1U) / 2U;
                std::uint32_t low = std::max(half, C);
                if (low > T) {
                    low = T;
                }
                const double u = rng_uniform(config.seed, set_id, 0, i, 0,
                                             PURPOSE_DEADLINE, 0);
                const std::uint64_t span =
                    static_cast<std::uint64_t>(T) - low + 1ULL;
                std::uint64_t draw =
                    static_cast<std::uint64_t>(u * static_cast<double>(span));
                if (draw >= span) {
                    draw = span - 1;
                }
                D = low + static_cast<std::uint32_t>(draw);
            }

            tasks.push_back(Task{C, T, D, i});
            actual += static_cast<double>(C) / static_cast<double>(T);
        }

        std::sort(tasks.begin(), tasks.end(),
                  [](const Task& a, const Task& b) {
                      if (a.T != b.T) {
                          return a.T < b.T;
                      }
                      return a.original_index < b.original_index;
                  });

        TaskSet set;
        set.tasks = std::move(tasks);
        assert_uint32_sums(set);
        batch.sets[set_id] = std::move(set);
        batch.actual_utilization[set_id] = actual;
    }

    return batch;
}

}  // namespace gpu_rta
