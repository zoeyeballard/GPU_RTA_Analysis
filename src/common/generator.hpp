#pragma once

#include "task_types.hpp"

#include <cstdint>
#include <string>

namespace gpu_rta {

enum class PeriodMode : std::uint32_t {
    LogUniform = 0,
    Harmonic = 1,
};

enum class DeadlineMode : std::uint32_t {
    Implicit = 0,
    Constrained = 1,
};

struct GeneratorConfig {
    std::uint64_t seed = 0x6a09e667f3bcc909ULL;
    std::uint32_t num_sets = 100000;
    std::uint32_t num_tasks = 8;
    double target_utilization = 0.8;
    std::uint32_t period_min = 1000;
    std::uint32_t period_max = 100000;
    PeriodMode period_mode = PeriodMode::LogUniform;
    DeadlineMode deadline_mode = DeadlineMode::Implicit;
};

Batch generate_batch(const GeneratorConfig& config);

}  // namespace gpu_rta
