#include "generator.hpp"
#include "phase9_config.hpp"
#include "rta.hpp"
#include "rta_cuda.hpp"
#include "rng.hpp"
#include "simulator.hpp"
#include "simulator_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double WILSON_Z = 1.959963984540054;

struct NamedTable {
    std::string name;
    gpu_rta::QuantileTable table;
};

struct SelectedSet {
    std::uint32_t source_id = 0;
    std::uint32_t category = 0;
    std::uint32_t ratio_bin = 0;
    double max_ratio = 0.0;
};

struct SimRecord {
    std::uint32_t category = 0;
    std::uint32_t ratio_bin = 0;
    double max_ratio = 0.0;
    std::uint32_t jobs = 0;
    std::uint32_t misses = 0;
    std::uint32_t trials_with_miss = 0;
};

struct Interval {
    bool valid = false;
    double estimate = 0.0;
    double low = 0.0;
    double high = 0.0;
    double effective_n = 0.0;
};

std::vector<double> parse_double_list(
    const gpu_rta::Phase9Config& config, const std::string& key) {
    std::vector<double> values;
    for (const std::string& value : config.list_value(key)) {
        values.push_back(std::stod(value));
    }
    return values;
}

std::vector<std::uint32_t> parse_uint_list(
    const gpu_rta::Phase9Config& config, const std::string& key) {
    std::vector<std::uint32_t> values;
    for (const std::string& value : config.list_value(key)) {
        values.push_back(static_cast<std::uint32_t>(std::stoul(value)));
    }
    return values;
}

std::vector<NamedTable> make_tables(
    const gpu_rta::Phase9Config& config) {
    std::vector<NamedTable> tables;
    for (const std::string& model : config.list_value("execution_models")) {
        if (model == "uniform") {
            tables.push_back({
                model,
                gpu_rta::make_uniform_table(
                    config.double_value("uniform_beta"))});
        } else if (model == "lognormal") {
            tables.push_back({
                model,
                gpu_rta::make_lognormal_table(
                    config.double_value("lognormal_mean"),
                    config.double_value("lognormal_sigma"))});
        } else if (model == "empirical") {
            tables.push_back({
                model,
                gpu_rta::load_empirical_table(
                    config.string_value("empirical_path").c_str())});
        } else {
            throw std::runtime_error("unknown execution model: " + model);
        }
    }
    return tables;
}

gpu_rta::PeriodMode parse_period_mode(const std::string& mode) {
    if (mode == "log_uniform") return gpu_rta::PeriodMode::LogUniform;
    if (mode == "harmonic_ish" || mode == "harmonic") {
        return gpu_rta::PeriodMode::Harmonic;
    }
    throw std::runtime_error("unknown period mode: " + mode);
}

gpu_rta::DeadlineMode parse_deadline_mode(const std::string& mode) {
    if (mode == "implicit") return gpu_rta::DeadlineMode::Implicit;
    if (mode == "constrained") return gpu_rta::DeadlineMode::Constrained;
    throw std::runtime_error("unknown deadline mode: " + mode);
}

gpu_rta::SimulatorCudaMapping parse_sim_mapping(
    const std::string& mapping) {
    if (mapping == "thread_per_trial") {
        return gpu_rta::SimulatorCudaMapping::ThreadPerTrial;
    }
    if (mapping == "warp_per_set") {
        return gpu_rta::SimulatorCudaMapping::WarpPerSet;
    }
    throw std::runtime_error("unknown simulator mapping: " + mapping);
}

std::pair<double, double> wilson(double proportion, double n) {
    if (n <= 0.0) return {0.0, 0.0};
    proportion = std::max(0.0, std::min(1.0, proportion));
    const double z2 = WILSON_Z * WILSON_Z;
    const double denominator = 1.0 + z2 / n;
    const double center =
        (proportion + z2 / (2.0 * n)) / denominator;
    const double radius =
        WILSON_Z *
        std::sqrt((proportion * (1.0 - proportion) / n) +
                  (z2 / (4.0 * n * n))) /
        denominator;
    return {std::max(0.0, center - radius),
            std::min(1.0, center + radius)};
}

Interval stratified_binary(
    const std::vector<SimRecord>& records,
    const std::vector<std::uint64_t>& population,
    std::uint32_t category_count,
    const std::vector<std::uint32_t>* selected_bin,
    const std::vector<std::uint64_t>* bin_population,
    std::uint32_t selected_bin_id) {
    Interval result;
    std::vector<std::uint64_t> sample_count(category_count, 0);
    std::vector<std::uint64_t> successes(category_count, 0);
    std::uint64_t population_total = 0;
    for (std::uint32_t c = 0; c < category_count; ++c) {
        population_total += population[c];
    }
    if (population_total == 0) return result;

    for (const SimRecord& record : records) {
        if (selected_bin != nullptr &&
            record.ratio_bin != selected_bin_id) {
            continue;
        }
        ++sample_count[record.category];
        if (record.trials_with_miss == 0) {
            ++successes[record.category];
        }
    }

    double estimate = 0.0;
    double inverse_effective_n = 0.0;
    for (std::uint32_t c = 0; c < category_count; ++c) {
        std::uint64_t pop = population[c];
        if (bin_population != nullptr) {
            pop = (*bin_population)[
                static_cast<std::size_t>(selected_bin_id) *
                    category_count + c];
        }
        if (pop == 0) continue;
        if (sample_count[c] == 0) return result;
        const double weight =
            static_cast<double>(pop) /
            static_cast<double>(population_total);
        const double p =
            static_cast<double>(successes[c]) /
            static_cast<double>(sample_count[c]);
        estimate += weight * p;
        inverse_effective_n +=
            weight * weight / static_cast<double>(sample_count[c]);
    }
    if (inverse_effective_n <= 0.0) return result;
    const double effective_n = 1.0 / inverse_effective_n;
    const auto ci = wilson(estimate, effective_n);
    result.valid = true;
    result.estimate = estimate;
    result.low = ci.first;
    result.high = ci.second;
    result.effective_n = effective_n;
    return result;
}

Interval stratified_job_miss(
    const std::vector<SimRecord>& records,
    const std::vector<std::uint64_t>& population,
    std::uint32_t category_count,
    const std::vector<std::uint64_t>* bin_population,
    std::uint32_t selected_bin_id,
    bool use_bin) {
    Interval result;
    std::vector<std::uint64_t> sample_count(category_count, 0);
    std::vector<std::uint64_t> jobs(category_count, 0);
    std::vector<std::uint64_t> misses(category_count, 0);
    std::uint64_t population_total = 0;
    for (std::uint32_t c = 0; c < category_count; ++c) {
        population_total += use_bin
            ? (*bin_population)[
                  static_cast<std::size_t>(selected_bin_id) *
                      category_count + c]
            : population[c];
    }
    if (population_total == 0) return result;

    for (const SimRecord& record : records) {
        if (use_bin && record.ratio_bin != selected_bin_id) continue;
        ++sample_count[record.category];
        jobs[record.category] += record.jobs;
        misses[record.category] += record.misses;
    }

    double weighted_miss_rate = 0.0;
    double weighted_jobs_per_set = 0.0;
    for (std::uint32_t c = 0; c < category_count; ++c) {
        const std::uint64_t pop = use_bin
            ? (*bin_population)[
                  static_cast<std::size_t>(selected_bin_id) *
                      category_count + c]
            : population[c];
        if (pop == 0) continue;
        if (sample_count[c] == 0 || jobs[c] == 0) return result;
        const double mean_jobs =
            static_cast<double>(jobs[c]) /
            static_cast<double>(sample_count[c]);
        const double p =
            static_cast<double>(misses[c]) /
            static_cast<double>(jobs[c]);
        const double pop_weight =
            static_cast<double>(pop) /
            static_cast<double>(population_total);
        weighted_miss_rate += pop_weight * mean_jobs * p;
        weighted_jobs_per_set += pop_weight * mean_jobs;
    }
    if (weighted_jobs_per_set <= 0.0) return result;
    const double estimate =
        weighted_miss_rate / weighted_jobs_per_set;

    double inverse_effective_n = 0.0;
    for (std::uint32_t c = 0; c < category_count; ++c) {
        const std::uint64_t pop = use_bin
            ? (*bin_population)[
                  static_cast<std::size_t>(selected_bin_id) *
                      category_count + c]
            : population[c];
        if (pop == 0) continue;
        const double mean_jobs =
            static_cast<double>(jobs[c]) /
            static_cast<double>(sample_count[c]);
        const double pop_weight =
            static_cast<double>(pop) /
            static_cast<double>(population_total);
        const double job_weight =
            pop_weight * mean_jobs / weighted_jobs_per_set;
        inverse_effective_n +=
            job_weight * job_weight / static_cast<double>(jobs[c]);
    }
    if (inverse_effective_n <= 0.0) return result;
    const double effective_n = 1.0 / inverse_effective_n;
    const auto ci = wilson(estimate, effective_n);
    result.valid = true;
    result.estimate = estimate;
    result.low = ci.first;
    result.high = ci.second;
    result.effective_n = effective_n;
    return result;
}

std::vector<std::uint32_t> ranked_sample(
    const std::vector<std::uint32_t>& candidates,
    std::uint32_t requested,
    std::uint64_t seed,
    std::uint32_t purpose) {
    std::vector<std::pair<std::uint64_t, std::uint32_t>> ranked;
    ranked.reserve(candidates.size());
    for (std::uint32_t id : candidates) {
        ranked.push_back({
            gpu_rta::rng_from_key(
                gpu_rta::rng_key(seed, id, 0, 0, 0, purpose), 0),
            id});
    }
    std::sort(ranked.begin(), ranked.end());
    const std::size_t count =
        std::min<std::size_t>(requested, ranked.size());
    std::vector<std::uint32_t> output;
    output.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        output.push_back(ranked[i].second);
    }
    return output;
}

std::vector<SelectedSet> choose_sample(
    const std::vector<std::vector<std::uint32_t>>& categories,
    std::uint32_t requested,
    double boundary_fraction,
    double unsched_fraction,
    std::uint64_t seed,
    const std::vector<double>& ratios,
    const std::vector<double>& edges) {
    const std::uint32_t category_count = 3;
    std::vector<std::uint32_t> target(category_count, 0);
    const std::uint32_t boundary_target =
        std::min(requested, static_cast<std::uint32_t>(
            std::llround(requested * boundary_fraction)));
    target[0] = std::min(
        static_cast<std::uint32_t>(
            std::llround(requested * unsched_fraction)),
        boundary_target);
    target[1] = boundary_target - target[0];
    target[2] = requested - boundary_target;

    std::vector<SelectedSet> selected;
    selected.reserve(requested);
    std::vector<bool> used(ratios.size(), false);
    for (std::uint32_t category = 0;
         category < category_count; ++category) {
        std::vector<std::vector<std::uint32_t>> ids_by_bin(
            edges.size() + 1);
        for (std::uint32_t id : categories[category]) {
            const auto upper =
                std::upper_bound(edges.begin(), edges.end(), ratios[id]);
            ids_by_bin[static_cast<std::size_t>(
                upper - edges.begin())].push_back(id);
        }

        std::vector<std::uint32_t> quota(ids_by_bin.size(), 0);
        std::uint32_t active_bins = 0;
        for (const auto& bin_ids : ids_by_bin) {
            if (!bin_ids.empty()) ++active_bins;
        }
        const std::uint32_t category_target = std::min(
            target[category],
            static_cast<std::uint32_t>(categories[category].size()));
        if (category_target < active_bins) {
            throw std::runtime_error(
                "simulation sample too small to cover populated "
                "response-ratio strata");
        }
        for (std::size_t bin = 0; bin < ids_by_bin.size(); ++bin) {
            if (!ids_by_bin[bin].empty()) quota[bin] = 1;
        }
        for (std::uint32_t remaining =
                 category_target - active_bins;
             remaining > 0; --remaining) {
            std::size_t best_bin = ids_by_bin.size();
            double best_priority = -1.0;
            for (std::size_t bin = 0; bin < ids_by_bin.size(); ++bin) {
                if (quota[bin] >= ids_by_bin[bin].size()) continue;
                const double priority =
                    static_cast<double>(ids_by_bin[bin].size()) /
                    static_cast<double>(quota[bin] + 1);
                if (priority > best_priority) {
                    best_priority = priority;
                    best_bin = bin;
                }
            }
            if (best_bin == ids_by_bin.size()) break;
            ++quota[best_bin];
        }

        for (std::size_t bin = 0; bin < ids_by_bin.size(); ++bin) {
            const auto ids = ranked_sample(
                ids_by_bin[bin], quota[bin], seed,
                1000 + category * static_cast<std::uint32_t>(
                    ids_by_bin.size()) +
                    static_cast<std::uint32_t>(bin));
            for (std::uint32_t id : ids) {
                used[id] = true;
                selected.push_back(SelectedSet{
                    id, category, static_cast<std::uint32_t>(bin),
                    ratios[id]});
            }
        }
    }

    if (selected.size() < requested) {
        std::vector<std::uint32_t> remaining;
        for (std::uint32_t id = 0; id < used.size(); ++id) {
            if (!used[id]) remaining.push_back(id);
        }
        const auto fill = ranked_sample(
            remaining,
            static_cast<std::uint32_t>(requested - selected.size()),
            seed, 999);
        for (std::uint32_t id : fill) {
            const std::uint32_t category =
                !categories[0].empty() &&
                std::binary_search(categories[0].begin(),
                                   categories[0].end(), id)
                    ? 0
                    : !categories[1].empty() &&
                              std::binary_search(categories[1].begin(),
                                                 categories[1].end(), id)
                          ? 1 : 2;
            const auto upper =
                std::upper_bound(edges.begin(), edges.end(), ratios[id]);
            selected.push_back(SelectedSet{
                id, category,
                static_cast<std::uint32_t>(upper - edges.begin()),
                ratios[id]});
        }
    }
    return selected;
}

std::string bin_label(const std::vector<double>& edges,
                      std::uint32_t bin) {
    if (bin == 0) {
        return "lt_" + std::to_string(edges[0]);
    }
    if (bin < edges.size()) {
        return std::to_string(edges[bin - 1]) + "_" +
               std::to_string(edges[bin]);
    }
    return "ge_" + std::to_string(edges.back());
}

std::pair<double, double> mean_median_probability(
    const std::vector<SimRecord>& records,
    const std::vector<std::uint64_t>& population) {
    std::uint64_t population_total =
        std::accumulate(population.begin(), population.end(),
                        std::uint64_t{0});
    if (population_total == 0) return {0.0, 0.0};

    double weighted_sum = 0.0;
    std::vector<std::pair<double, double>> weighted_values;
    std::vector<std::uint64_t> sample_count(population.size(), 0);
    for (const SimRecord& record : records) {
        ++sample_count[record.category];
    }
    for (std::size_t category = 0;
         category < population.size(); ++category) {
        if (population[category] != 0 && sample_count[category] == 0) {
            throw std::runtime_error(
                "simulation sampling omitted a nonempty stratum");
        }
    }
    for (const SimRecord& record : records) {
        if (record.jobs == 0) continue;
        const double p =
            static_cast<double>(record.misses) / record.jobs;
        const double weight =
            static_cast<double>(population[record.category]) /
            static_cast<double>(sample_count[record.category]);
        weighted_sum += p * weight;
        weighted_values.push_back({p, weight});
    }
    const double mean =
        weighted_sum / static_cast<double>(population_total);
    std::sort(weighted_values.begin(), weighted_values.end());
    double cumulative = 0.0;
    double median = 0.0;
    for (const auto& value : weighted_values) {
        cumulative += value.second;
        if (cumulative >= population_total * 0.5) {
            median = value.first;
            break;
        }
    }
    return {mean, median};
}

void write_plan(const gpu_rta::Phase9Config& config,
                const std::vector<double>& utilizations,
                const std::vector<std::uint32_t>& tasks,
                const std::vector<std::string>& period_modes,
                const std::vector<std::string>& deadline_modes,
                const std::vector<NamedTable>& tables,
                std::uint32_t sets_per_util) {
    std::ifstream calibration("results/phase9_calibration.csv");
    if (!calibration) {
        throw std::runtime_error(
            "run phase9_calibrate before phase9_experiment");
    }
    std::string header;
    std::getline(calibration, header);
    std::string line;
    double worst_openmp_wall_ms = 0.0;
    double worst_thread_wall_ms = 0.0;
    double worst_warp_wall_ms = 0.0;
    while (std::getline(calibration, line)) {
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) fields.push_back(field);
        if (fields.size() >= 12) {
            const double wall_ms = std::stod(fields[7]);
            if (fields[0] == "openmp") {
                worst_openmp_wall_ms =
                    std::max(worst_openmp_wall_ms, wall_ms);
            } else if (fields[0] == "cuda" &&
                       fields[1] == "thread-per-trial") {
                worst_thread_wall_ms =
                    std::max(worst_thread_wall_ms, wall_ms);
            } else if (fields[0] == "cuda" &&
                       fields[1] == "warp-per-set") {
                worst_warp_wall_ms =
                    std::max(worst_warp_wall_ms, wall_ms);
            }
        }
    }
    if (worst_openmp_wall_ms <= 0.0 ||
        worst_thread_wall_ms <= 0.0 ||
        worst_warp_wall_ms <= 0.0) {
        throw std::runtime_error(
            "calibration CSV is missing CPU or CUDA mapping measurements");
    }

    const std::uint64_t rta_sets_per_combo =
        static_cast<std::uint64_t>(sets_per_util) * utilizations.size();
    const std::uint64_t combo_count =
        tasks.size() * period_modes.size() * deadline_modes.size();
    const std::uint64_t rta_total = rta_sets_per_combo * combo_count;
    const std::uint64_t simulation_cells =
        tasks.size() * period_modes.size() * deadline_modes.size() *
        utilizations.size();
    const std::uint64_t all_sim_cells =
        simulation_cells * tables.size();
    const double task_scale =
        static_cast<double>(*std::max_element(tasks.begin(), tasks.end())) /
        static_cast<double>(config.uint_value("calibration_tasks"));
    const double projected_cell_ms =
        worst_warp_wall_ms *
        static_cast<double>(config.uint_value("simulation_sets_per_cell")) /
        static_cast<double>(config.uint_value("calibration_sets")) *
        std::max(1.0, task_scale);
    const double projected_model_ms =
        projected_cell_ms * simulation_cells;

    std::ofstream plan("results/phase9_plan.csv");
    plan << "key,value\n";
    plan << "utilization_cells," << utilizations.size() << '\n'
         << "task_count_cells," << tasks.size() << '\n'
         << "period_mode_cells," << period_modes.size() << '\n'
         << "deadline_mode_cells," << deadline_modes.size() << '\n'
         << "execution_model_cells," << tables.size() << '\n'
         << "sets_per_utilization_cell," << sets_per_util << '\n'
         << "rta_sets_per_task_period_deadline_combo,"
         << rta_sets_per_combo << '\n'
         << "rta_total_sets," << rta_total << '\n'
         << "simulation_sets_per_cell,"
         << config.uint_value("simulation_sets_per_cell") << '\n'
         << "simulation_cells_per_model," << simulation_cells << '\n'
         << "simulation_cells_all_models," << all_sim_cells << '\n'
         << "simulation_trials,"
         << config.uint_value("simulation_trials") << '\n'
         << "calibration_worst_openmp_wall_ms,"
         << worst_openmp_wall_ms << '\n'
         << "calibration_worst_thread_per_trial_wall_ms,"
         << worst_thread_wall_ms << '\n'
         << "calibration_worst_warp_ms_per_cell,"
         << std::setprecision(12) << worst_warp_wall_ms << '\n'
         << "projected_worst_cell_ms,"
         << projected_cell_ms << '\n'
         << "projected_model_sweep_ms,"
         << projected_model_ms << '\n'
         << "projected_all_model_sweeps_ms,"
         << projected_model_ms * tables.size() << '\n';
    plan.close();

    std::ofstream report("results/experiment_sizes.md");
    report << "# Phase 9 Experiment Sizes\n\n"
           << "This sizing record was generated from `config/phase9.conf` and "
              "`phase9_calibration.csv` by the Phase 9 experiment code. "
              "Detailed calibration measurements are in "
              "`results/phase9_calibration.csv`; experiment volumes and "
              "projections are in `results/phase9_plan.csv`.\n\n"
           << "## Configuration and volume\n\n"
           << "- Utilization cells: `" << utilizations.size()
           << "`; range and step are read from the configuration.\n"
           << "- RTA: `" << sets_per_util << "` sets per utilization cell, "
              "at least `" << rta_sets_per_combo
           << "` per task-count/period/deadline combination; total "
              "configured RTA volume `" << rta_total << "` sets.\n"
           << "- Simulation: `"
           << config.uint_value("simulation_sets_per_cell")
           << "` sampled sets per cell and `"
           << config.uint_value("simulation_trials")
           << "` trials per sampled set for each configured execution model.\n"
           << "- Near-boundary sampling targets `"
           << config.double_value("boundary_sample_fraction")
           << "` of the simulation sample from RTA-unschedulable or "
              "near-boundary strata; RTA-unschedulable sets receive a target "
              "fraction of `"
           << config.double_value("unsched_sample_fraction") << "`.\n\n"
           << "Simulation estimates are weighted back to the full generated "
              "population across RTA categories and response-ratio bins. "
              "Wilson bounds use the corresponding weight-derived effective "
              "sample sizes; interpret them as approximate intervals for this "
              "stratified design. Empty population bins are reported as `NA`.\n\n"
           << "## Calibration and projected runtime\n\n"
           << "Calibration used the CPU OpenMP reference and both CUDA mappings "
              "on the configured calibration sample, at the configured task "
              "count. The slowest measured OpenMP, thread-per-trial, and "
              "warp-per-set rows were `"
           << worst_openmp_wall_ms << "`, `" << worst_thread_wall_ms
           << "`, and `" << worst_warp_wall_ms
           << "` ms, respectively. The conservative per-cell projection "
              "uses the configured warp-per-set mapping and scales it by the "
              "simulation sample ratio and the largest/configured calibration "
              "task-count ratio; that yields `"
           << projected_cell_ms
           << "` ms per simulation cell. The projected sweep for one execution "
              "model is `"
           << projected_model_ms
           << "` ms, below the per-experiment ten-minute limit. These are "
              "projections, not measured experiment runtimes.\n\n"
           << "The empirical execution model uses the synthetic stand-in "
              "documented in `data/README.md`, not measured latency samples.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string config_path =
            argc > 1 ? argv[1] : "config/phase9.conf";
        const gpu_rta::Phase9Config config(config_path);
        const std::vector<std::uint32_t> task_counts =
            parse_uint_list(config, "task_counts");
        const std::vector<std::string> period_modes =
            config.list_value("period_modes");
        const std::vector<std::string> deadline_modes =
            config.list_value("deadline_modes");
        const std::vector<NamedTable> tables = make_tables(config);
        const std::vector<double> bin_edges =
            parse_double_list(config, "response_ratio_edges");
        if (!std::is_sorted(bin_edges.begin(), bin_edges.end()) ||
            std::adjacent_find(bin_edges.begin(), bin_edges.end()) !=
                bin_edges.end()) {
            throw std::runtime_error(
                "response-ratio edges must be strictly increasing");
        }

        const double start_u = config.double_value("util_start");
        const double end_u = config.double_value("util_end");
        const double step_u = config.double_value("util_step");
        if (!(step_u > 0.0) || end_u < start_u) {
            throw std::runtime_error("invalid utilization range");
        }
        const std::uint32_t utilization_intervals =
            static_cast<std::uint32_t>(
                std::llround((end_u - start_u) / step_u));
        if (std::abs(start_u + utilization_intervals * step_u - end_u) >
            1e-9) {
            throw std::runtime_error(
                "utilization range is not divisible by configured step");
        }
        std::vector<double> utilizations;
        for (std::uint32_t i = 0; i <= utilization_intervals; ++i) {
            utilizations.push_back(start_u + i * step_u);
        }
        const std::uint32_t required_total =
            static_cast<std::uint32_t>(
                config.uint_value("rta_total_sets_per_combo"));
        const std::uint32_t sets_per_util =
            (required_total +
             static_cast<std::uint32_t>(utilizations.size()) - 1) /
            static_cast<std::uint32_t>(utilizations.size());
        write_plan(config, utilizations, task_counts, period_modes,
                   deadline_modes, tables, sets_per_util);

        std::ofstream results("results/phase9_results.csv");
        std::ofstream bins("results/phase9_miss_probability_bins.csv");
        if (!results || !bins) {
            throw std::runtime_error(
                "unable to create Phase 9 result CSV files");
        }
        results
            << "n_tasks,period_mode,deadline_mode,utilization,execution_model,"
               "rta_sets,rta_schedulable,rta_sched_fraction,"
               "rta_sched_wilson_low,rta_sched_wilson_high,rta_gpu_wall_ms,"
               "sim_sets_requested,sim_sets_sampled,simulation_trials,"
               "boundary_population,unsched_population,sim_miss_free_fraction,"
               "sim_miss_free_wilson_low,sim_miss_free_wilson_high,"
               "mean_set_job_miss_probability,"
               "median_set_job_miss_probability,"
               "pooled_job_miss_probability,"
               "pooled_job_miss_wilson_low,pooled_job_miss_wilson_high,"
               "analytical_pessimism_gap,"
               "pessimism_gap_wilson_low,pessimism_gap_wilson_high,"
               "sim_h2d_ms,sim_kernel_ms,sim_d2h_ms\n";
        bins << "n_tasks,period_mode,deadline_mode,utilization,"
                "execution_model,response_ratio_bin,population_sets,"
                "sampled_sets,misses,jobs,miss_probability,"
                "wilson_low,wilson_high\n";

        const std::uint64_t base_seed = config.uint_value("seed");
        const std::uint32_t simulation_trials =
            static_cast<std::uint32_t>(
                config.uint_value("simulation_trials"));
        const std::uint32_t horizon_factor =
            static_cast<std::uint32_t>(
                config.uint_value("horizon_factor"));
        const std::uint32_t max_period =
            static_cast<std::uint32_t>(
                config.uint_value("period_max"));
        const double near_boundary =
            config.double_value("near_boundary_ratio");
        const double boundary_fraction =
            config.double_value("boundary_sample_fraction");
        const double unsched_fraction =
            config.double_value("unsched_sample_fraction");
        if (boundary_fraction < 0.0 || boundary_fraction > 1.0 ||
            unsched_fraction < 0.0 ||
            unsched_fraction > boundary_fraction ||
            !std::isfinite(near_boundary) || near_boundary < 0.0 ||
            config.uint_value("simulation_sets_per_cell") == 0 ||
            config.uint_value("simulation_trials") == 0 ||
            config.uint_value("horizon_factor") == 0) {
            throw std::runtime_error(
                "invalid Phase 9 simulation sampling configuration");
        }
        const std::uint32_t requested_sim_sets =
            static_cast<std::uint32_t>(
                config.uint_value("simulation_sets_per_cell"));
        const std::uint32_t rta_block_size =
            static_cast<std::uint32_t>(
                config.uint_value("rta_block_size"));
        const std::uint32_t sim_block_size =
            static_cast<std::uint32_t>(
                config.uint_value("simulation_block_size"));
        const auto sim_mapping =
            parse_sim_mapping(config.string_value("simulation_mapping"));
        const std::string binning_value =
            config.string_value("simulation_bin_by_event_estimate");
        if (binning_value != "true" && binning_value != "false") {
            throw std::runtime_error(
                "simulation_bin_by_event_estimate must be true or false");
        }

        std::uint64_t combo_index = 0;
        for (std::uint32_t n_tasks : task_counts) {
            for (const std::string& period_name : period_modes) {
                for (const std::string& deadline_name : deadline_modes) {
                    for (std::uint32_t u_index = 0;
                         u_index < utilizations.size(); ++u_index) {
                        const double utilization = utilizations[u_index];
                        gpu_rta::GeneratorConfig generator;
                        generator.seed = gpu_rta::mix64(
                            base_seed ^ (combo_index << 32) ^ u_index);
                        generator.num_sets = sets_per_util;
                        generator.num_tasks = n_tasks;
                        generator.target_utilization = utilization;
                        generator.period_min =
                            static_cast<std::uint32_t>(
                                config.uint_value("period_min"));
                        generator.period_max = max_period;
                        generator.period_mode =
                            parse_period_mode(period_name);
                        generator.deadline_mode =
                            parse_deadline_mode(deadline_name);
                        const gpu_rta::Batch batch =
                            gpu_rta::generate_batch(generator);

                        const auto rta_start = Clock::now();
                        const gpu_rta::CudaRtaOutput rta =
                            gpu_rta::rta_batch_cuda(
                                batch,
                                static_cast<int>(rta_block_size), true);
                        const double rta_wall_ms =
                            std::chrono::duration<double, std::milli>(
                                Clock::now() - rta_start).count();

                        std::uint64_t schedulable_count = 0;
                        std::uint64_t unschedulable_count = 0;
                        std::vector<double> ratios(batch.num_sets, 0.0);
                        std::vector<std::vector<std::uint32_t>> categories(3);
                        std::vector<std::uint64_t> category_population(3, 0);
                        const std::uint32_t bin_count =
                            static_cast<std::uint32_t>(bin_edges.size() + 1);
                        std::vector<std::uint64_t> bin_population(
                            static_cast<std::size_t>(bin_count) * 3, 0);
                        std::uint64_t boundary_population = 0;

                        for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
                            const gpu_rta::RtaSetResult& set_result =
                                rta.sets[s];
                            double max_ratio = 0.0;
                            for (std::uint32_t i = 0;
                                 i < batch.n[s]; ++i) {
                                const std::uint32_t deadline =
                                    batch.sets[s].tasks[i].D;
                                const double ratio =
                                    static_cast<double>(
                                        set_result.tasks[i].response_time) /
                                    static_cast<double>(deadline);
                                max_ratio = std::max(max_ratio, ratio);
                            }
                            ratios[s] = max_ratio;
                            const std::uint32_t category =
                                !set_result.schedulable ? 0
                                : max_ratio >= near_boundary ? 1 : 2;
                            categories[category].push_back(s);
                            ++category_population[category];
                            const auto upper =
                                std::upper_bound(bin_edges.begin(),
                                                 bin_edges.end(), max_ratio);
                            const std::uint32_t bin_id =
                                static_cast<std::uint32_t>(
                                    upper - bin_edges.begin());
                            ++bin_population[
                                static_cast<std::size_t>(bin_id) * 3 +
                                category];
                            if (category == 0 || category == 1) {
                                ++boundary_population;
                            }
                            if (set_result.schedulable) {
                                ++schedulable_count;
                            } else {
                                ++unschedulable_count;
                            }
                        }

                        const double schedulable_fraction =
                            static_cast<double>(schedulable_count) /
                            batch.num_sets;
                        const auto rta_ci =
                            wilson(schedulable_fraction, batch.num_sets);
                        const Interval rta_interval{
                            true, schedulable_fraction, rta_ci.first,
                            rta_ci.second,
                            static_cast<double>(batch.num_sets)};

                        const std::uint32_t sample_count =
                            std::min(requested_sim_sets, batch.num_sets);
                        const std::vector<SelectedSet> selected =
                            choose_sample(
                                categories, sample_count,
                                boundary_fraction, unsched_fraction,
                                generator.seed, ratios, bin_edges);
                        gpu_rta::Batch simulation_batch;
                        simulation_batch.num_sets =
                            static_cast<std::uint32_t>(selected.size());
                        simulation_batch.n.reserve(selected.size());
                        simulation_batch.sets.reserve(selected.size());
                        simulation_batch.actual_utilization.reserve(
                            selected.size());
                        std::vector<std::uint64_t> sampled_by_category(3, 0);
                        for (const SelectedSet& item : selected) {
                            simulation_batch.sets.push_back(
                                batch.sets[item.source_id]);
                            simulation_batch.n.push_back(
                                batch.n[item.source_id]);
                            simulation_batch.actual_utilization.push_back(
                                batch.actual_utilization[item.source_id]);
                            ++sampled_by_category[item.category];
                        }

                        gpu_rta::SimulationConfig simulation;
                        simulation.mode =
                            gpu_rta::ExecutionMode::Stochastic;
                        simulation.seed = generator.seed;
                        simulation.trials = simulation_trials;
                        simulation.horizon_factor = horizon_factor;

                        for (const NamedTable& named : tables) {
                            const gpu_rta::SimulatorCudaOutput sim =
                                gpu_rta::simulate_batch_cuda(
                                    simulation_batch, simulation,
                                    named.table, sim_mapping,
                                    binning_value == "true",
                                    sim_block_size);
                            std::vector<SimRecord> records;
                            records.reserve(selected.size());
                            for (std::uint32_t i = 0;
                                 i < selected.size(); ++i) {
                                const gpu_rta::SetSimulationResult& set =
                                    sim.sets[i];
                                if (rta.sets[selected[i].source_id]
                                        .schedulable &&
                                    set.total_misses != 0) {
                                    throw std::runtime_error(
                                        "Phase 9 I3 assertion failed");
                                }
                                records.push_back(SimRecord{
                                    selected[i].category,
                                    selected[i].ratio_bin,
                                    selected[i].max_ratio,
                                    set.total_jobs,
                                    set.total_misses,
                                    set.trials_with_miss});
                            }

                            const Interval miss_free =
                                stratified_binary(
                                    records, category_population, 3,
                                    nullptr, nullptr, 0);
                            const Interval pooled_job_miss =
                                stratified_job_miss(
                                    records, category_population, 3,
                                    nullptr, 0, false);
                            const Interval pess_gap =
                                stratified_binary(
                                    records,
                                    std::vector<std::uint64_t>{
                                        category_population[0], 0, 0},
                                    3, nullptr, nullptr, 0);
                            const auto mean_median =
                                mean_median_probability(
                                    records, category_population);

                            std::uint64_t unsched_sample_count = 0;
                            for (const SimRecord& record : records) {
                                if (record.category == 0) {
                                    ++unsched_sample_count;
                                }
                            }

                            auto write_estimate =
                                [](std::ostream& out,
                                   const Interval& interval) {
                                    if (!interval.valid) {
                                        out << "NA,NA,NA";
                                    } else {
                                        out << interval.estimate << ','
                                            << interval.low << ','
                                            << interval.high;
                                    }
                                };

                            results << n_tasks << ',' << period_name << ','
                                    << deadline_name << ','
                                    << std::fixed << std::setprecision(6)
                                    << utilization << ',' << named.name << ','
                                    << batch.num_sets << ','
                                    << schedulable_count << ','
                                    << rta_interval.estimate << ','
                                    << rta_interval.low << ','
                                    << rta_interval.high << ','
                                    << rta_wall_ms << ','
                                    << requested_sim_sets << ','
                                    << selected.size() << ','
                                    << simulation_trials << ','
                                    << boundary_population << ','
                                    << unschedulable_count << ',';
                            write_estimate(results, miss_free);
                            results << ',' << mean_median.first << ','
                                    << mean_median.second << ',';
                            write_estimate(results, pooled_job_miss);
                            results << ',';
                            if (unsched_sample_count == 0) {
                                results << "NA,NA,NA";
                            } else {
                                write_estimate(results, pess_gap);
                            }
                            results << ',' << sim.h2d_ms << ','
                                    << sim.kernel_ms << ','
                                    << sim.d2h_ms << '\n';

                            for (std::uint32_t bin_id = 0;
                                 bin_id < bin_count; ++bin_id) {
                                const std::vector<std::uint64_t> bin_pop{
                                    bin_population[
                                        static_cast<std::size_t>(bin_id) * 3],
                                    bin_population[
                                        static_cast<std::size_t>(bin_id) * 3 + 1],
                                    bin_population[
                                        static_cast<std::size_t>(bin_id) * 3 + 2]};
                                std::uint64_t population_total =
                                    std::accumulate(bin_pop.begin(),
                                                    bin_pop.end(),
                                                    std::uint64_t{0});
                                std::uint64_t bin_sampled = 0;
                                std::uint64_t bin_misses = 0;
                                std::uint64_t bin_jobs = 0;
                                for (const SimRecord& record : records) {
                                    if (record.ratio_bin == bin_id) {
                                        ++bin_sampled;
                                        bin_misses += record.misses;
                                        bin_jobs += record.jobs;
                                    }
                                }
                                const Interval bin_interval =
                                    stratified_job_miss(
                                        records, category_population, 3,
                                        &bin_population, bin_id, true);
                                bins << n_tasks << ',' << period_name << ','
                                     << deadline_name << ','
                                     << std::fixed << std::setprecision(6)
                                     << utilization << ',' << named.name << ','
                                     << bin_label(bin_edges, bin_id) << ','
                                     << population_total << ','
                                     << bin_sampled << ',' << bin_misses << ','
                                     << bin_jobs << ',';
                                if (bin_interval.valid) {
                                    bins << bin_interval.estimate << ','
                                         << bin_interval.low << ','
                                         << bin_interval.high << '\n';
                                } else {
                                    bins << "NA,NA,NA\n";
                                }
                            }
                        }
                        results.flush();
                        bins.flush();
                    }
                    ++combo_index;
                }
            }
        }
        results.close();
        bins.close();
        std::cout << "Wrote results/phase9_results.csv and "
                     "results/phase9_miss_probability_bins.csv\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Phase 9 experiment failed: " << error.what() << '\n';
        return 1;
    }
}
