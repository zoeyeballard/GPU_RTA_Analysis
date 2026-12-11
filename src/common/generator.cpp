#include "generator.hpp"

#include "rng.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gpu_rta {

namespace {

// The purpose argument of rng_key. Separate values keep the period,
// utilization and deadline draws for one task independent of each other.
constexpr std::uint32_t PURPOSE_PERIOD = 1;
constexpr std::uint32_t PURPOSE_UTILIZATION = 2;
constexpr std::uint32_t PURPOSE_DEADLINE = 3;

// Keeps u strictly inside (0, 1) so pow(u, 1/i) in UUniFast never returns
// exactly 0 or 1, which would give a task zero utilization or all of it.
double clamp_uniform(double value) {
    if (value <= 0.0) {
        return 0.000000000001;
    }
    if (value >= 1.0) {
        return 0.999999999999;
    }
    return value;
}

// Two period modes. LogUniform spreads periods evenly on a log scale between
// period_min and period_max, so short and long periods are equally common.
// The other mode picks period_min * 2^k, which makes periods harmonic (each
// divides the next), the easy case for fixed-priority scheduling.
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

    // Example: period_min = 10, period_max = 100 gives exponent_max =
    // floor(log2(10)) = 3, so the choices are 10, 20, 40, 80.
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
    // This is safe because the output vectors were sized above, before the
    // parallel region, so no thread resizes a shared container; each thread
    // writes only slot set_id. The random numbers depend only on
    // (seed, set_id, task, purpose), never on which thread ran the set, so the
    // batch is identical for any thread count.
#pragma omp parallel for schedule(static)
    for (std::int64_t signed_set = 0;
         signed_set < static_cast<std::int64_t>(config.num_sets); ++signed_set) {
        const std::uint32_t set_id = static_cast<std::uint32_t>(signed_set);
        std::vector<double> utilization(config.num_tasks, 0.0);

        // UUniFast (Bini and Buttazzo): split the target utilization U among
        // n tasks so that every split is equally likely. Peel off one task at
        // a time from the top: keep sum * u^(1/i) for the remaining i-1 tasks
        // and give the difference to task i-1. Whatever is left goes to task 0.
        // The exponent 1/i is what makes the split uniform rather than
        // biased toward the first tasks.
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
            // C = U_i * T rounded, at least 1 and at most T. Rounding means the
            // set's real utilization drifts slightly from the target, which
            // is why actual_utilization is recorded separately.
            const double scaled = utilization[i] * static_cast<double>(T);
            std::uint32_t C =
                static_cast<std::uint32_t>(std::max(1.0, std::round(scaled)));
            C = std::min(C, T);

            // Implicit deadlines use D = T. Constrained deadlines draw D
            // uniformly from [max(ceil(T/2), C), T], so a deadline is never
            // shorter than the task's own execution time.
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

        // Rate-monotonic priority: a shorter period means a higher priority.
        // Sorting by T puts the highest-priority task at index 0, so every
        // RTA loop can treat "tasks 0..i-1" as "the tasks that can preempt
        // task i". Ties are broken by original index to keep the order
        // deterministic.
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
