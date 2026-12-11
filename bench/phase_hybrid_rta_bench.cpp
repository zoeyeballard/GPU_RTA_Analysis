// Hybrid CPU+GPU RTA sweep over the CPU share of each batch. Uses the same
// chunked generation (seed, chunk size, tasks, utilization) and checksum
// chaining as phase10_rta_throughput, so checksums are comparable with
// results/phase10_rta_throughput.csv.
#include "generator.hpp"
#include "rng.hpp"
#include "rta_hybrid.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
}

template <typename T>
std::vector<T> parse_list(const std::string& value) {
    std::vector<T> out;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        out.push_back(static_cast<T>(std::stod(item)));
    }
    if (out.empty()) throw std::invalid_argument("empty list: " + value);
    return out;
}

struct Totals {
    std::uint64_t cpu_sets = 0, gpu_sets = 0;
    double cpu_ms = 0, gpu_ms = 0, wall_ms = 0, h2d_ms = 0, kernel_ms = 0,
           d2h_ms = 0;
    std::uint64_t checksum = UINT64_C(1469598103934665603);
};

// Identical to add_checksum() in bench/phase10_rta_throughput.cpp.
void add_checksum(Totals& totals, const gpu_rta::RtaCompactResults& out,
                  std::uint32_t offset) {
    for (std::size_t i = 0; i < out.schedulable.size(); ++i) {
        std::uint64_t value =
            (static_cast<std::uint64_t>(out.schedulable[i] != 0) << 63) |
            (static_cast<std::uint64_t>(out.first_failing[i]) << 32) |
            out.total_iterations[i];
        value ^= static_cast<std::uint64_t>(offset + i);
        totals.checksum ^= value;
        totals.checksum *= UINT64_C(1099511628211);
    }
}

// Phase 10 checksum for (num_sets, tasks, utilization, chunk); empty if none.
std::string phase10_checksum(const std::string& path, std::uint32_t num_sets,
                             std::uint32_t tasks, double utilization,
                             std::uint32_t chunk) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);  // header
    std::string found;
    while (std::getline(in, line)) {
        std::vector<std::string> f;
        std::stringstream stream(line);
        std::string item;
        while (std::getline(stream, item, ',')) f.push_back(item);
        if (f.size() < 16) continue;
        if (std::stoul(f[1]) == tasks &&
            std::abs(std::stod(f[2]) - utilization) < 1e-9 &&
            std::stoul(f[3]) == num_sets && std::stoul(f[4]) == chunk) {
            if (!found.empty() && found != f[15]) {
                throw std::runtime_error("inconsistent Phase 10 checksums");
            }
            found = f[15];
        }
    }
    return found;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::uint32_t> sizes{100000, 10000000};
        std::vector<double> fractions{0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                                      0.6, 0.7, 0.8, 0.9, 1.0};
        std::uint32_t n_tasks = 16, chunk_size = 50000;
        double utilization = 0.8;
        std::uint64_t seed = UINT64_C(7640891576956012809);
        int repeats = 3;
        gpu_rta::HybridRtaConfig hybrid;
        std::vector<int> thread_counts{omp_get_max_threads()};
        std::string output_path = "results/phase_hybrid_rta.csv";
        std::string reference_path = "results/phase10_rta_throughput.csv";
        bool append = false;
        // Idle OpenMP workers spin by default (libgomp); a spinning pool
        // competes with the GPU driver thread, so the policy is recorded.
        const char* wait_env = std::getenv("OMP_WAIT_POLICY");
        const std::string wait_policy = wait_env ? wait_env : "default";

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const bool more = i + 1 < argc;
            if (arg == "--sizes" && more) {
                sizes = parse_list<std::uint32_t>(argv[++i]);
            } else if (arg == "--cpu-fractions" && more) {
                fractions = parse_list<double>(argv[++i]);
            } else if (arg == "--tasks" && more) {
                n_tasks = std::stoul(argv[++i]);
            } else if (arg == "--chunk-size" && more) {
                chunk_size = std::stoul(argv[++i]);
            } else if (arg == "--utilization" && more) {
                utilization = std::stod(argv[++i]);
            } else if (arg == "--seed" && more) {
                seed = std::stoull(argv[++i]);
            } else if (arg == "--repeats" && more) {
                repeats = std::stoi(argv[++i]);
            } else if (arg == "--cpu-threads" && more) {
                thread_counts = parse_list<int>(argv[++i]);
            } else if (arg == "--streams" && more) {
                hybrid.streams = std::stoul(argv[++i]);
            } else if (arg == "--subchunks" && more) {
                hybrid.subchunks = std::stoul(argv[++i]);
            } else if (arg == "--output" && more) {
                output_path = argv[++i];
            } else if (arg == "--append") {
                append = true;
            } else if (arg == "--reference" && more) {
                reference_path = argv[++i];
            } else {
                throw std::invalid_argument("unknown or incomplete argument: " +
                                            arg);
            }
        }
        if (n_tasks == 0 || n_tasks > gpu_rta::MAX_TASKS || chunk_size == 0 ||
            repeats < 1 ||
            *std::min_element(thread_counts.begin(), thread_counts.end()) < 1) {
            throw std::invalid_argument("invalid hybrid benchmark config");
        }
        for (double f : fractions) {
            gpu_rta::HybridRtaSession::cpu_share(1, f);  // validates range
        }

        std::ofstream output(output_path,
                             append ? std::ios::app : std::ios::trunc);
        if (!output) throw std::runtime_error("cannot open " + output_path);
        if (!append) output << "num_sets,n_tasks,utilization,chunk_size,cpu_fraction,"
                  "cpu_sets,gpu_sets,cpu_threads,streams,subchunks,repeats,"
                  "generation_ms,setup_ms,cpu_ms,gpu_ms,h2d_ms,kernel_ms,"
                  "d2h_ms,wall_ms,end_to_end_ms,sets_per_sec,"
                  "end_to_end_sets_per_sec,checksum,phase10_checksum,"
                  "checksum_match,omp_wait_policy\n";

        {
            // Create the CUDA context outside the timed setup.
            gpu_rta::HybridRtaSession warm(1, hybrid);
        }
        for (int threads : thread_counts) {
        hybrid.cpu_threads = threads;
        for (std::uint32_t num_sets : sizes) {
            const auto setup_start = Clock::now();
            gpu_rta::HybridRtaSession session(
                std::min(chunk_size, num_sets), hybrid);
            const double setup_ms = since_ms(setup_start);

            const std::size_t nf = fractions.size();
            std::vector<std::vector<Totals>> totals(
                nf, std::vector<Totals>(repeats));
            double generation_ms = 0.0;
            gpu_rta::RtaCompactResults out;
            std::uint32_t chunk_index = 0;
            for (std::uint32_t offset = 0; offset < num_sets; ++chunk_index) {
                const std::uint32_t count =
                    std::min(chunk_size, num_sets - offset);
                gpu_rta::GeneratorConfig config;
                config.seed = gpu_rta::mix64(
                    seed ^ static_cast<std::uint64_t>(offset));
                config.num_sets = count;
                config.num_tasks = n_tasks;
                config.target_utilization = utilization;
                const auto gen_start = Clock::now();
                const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
                generation_ms += since_ms(gen_start);

                // Rotate the fraction order per chunk so no fraction always
                // runs first (cold caches) on freshly generated data.
                for (int r = 0; r < repeats; ++r) {
                    for (std::size_t k = 0; k < nf; ++k) {
                        const std::size_t fi = (k + chunk_index) % nf;
                        const auto t =
                            session.run(batch, fractions[fi], out);
                        Totals& acc = totals[fi][r];
                        acc.cpu_sets += t.cpu_sets;
                        acc.gpu_sets += t.gpu_sets;
                        acc.cpu_ms += t.cpu_ms;
                        acc.gpu_ms += t.gpu_ms;
                        acc.wall_ms += t.wall_ms;
                        acc.h2d_ms += t.gpu.h2d_ms;
                        acc.kernel_ms += t.gpu.kernel_ms;
                        acc.d2h_ms += t.gpu.d2h_ms;
                        add_checksum(acc, out, offset);
                    }
                }
                offset += count;
            }

            const std::string reference = phase10_checksum(
                reference_path, num_sets, n_tasks, utilization, chunk_size);
            const std::uint64_t expected = totals[0][0].checksum;
            for (std::size_t fi = 0; fi < nf; ++fi) {
                for (int r = 0; r < repeats; ++r) {
                    if (totals[fi][r].checksum != expected) {
                        throw std::runtime_error(
                            "hybrid checksum differs across fractions");
                    }
                }
                // Report the repeat with the median wall time.
                std::vector<Totals> runs = totals[fi];
                std::sort(runs.begin(), runs.end(),
                          [](const Totals& a, const Totals& b) {
                              return a.wall_ms < b.wall_ms;
                          });
                const Totals& m = runs[runs.size() / 2];
                const double end_to_end = generation_ms + setup_ms + m.wall_ms;
                const std::string checksum = std::to_string(m.checksum);
                const std::string match = reference.empty()
                    ? "no-reference"
                    : (reference == checksum ? "true" : "false");
                if (match == "false") {
                    throw std::runtime_error(
                        "hybrid checksum differs from Phase 10 at " +
                        std::to_string(num_sets) + " sets");
                }
                output << num_sets << ',' << n_tasks << ',' << std::fixed
                       << std::setprecision(6) << utilization << ','
                       << chunk_size << ',' << std::setprecision(3)
                       << fractions[fi] << ',' << m.cpu_sets << ','
                       << m.gpu_sets << ',' << hybrid.cpu_threads << ','
                       << hybrid.streams << ',' << hybrid.subchunks << ','
                       << repeats << ',' << std::setprecision(6)
                       << generation_ms << ',' << setup_ms << ',' << m.cpu_ms
                       << ',' << m.gpu_ms << ',' << m.h2d_ms << ','
                       << m.kernel_ms << ',' << m.d2h_ms << ',' << m.wall_ms
                       << ',' << end_to_end << ','
                       << num_sets * 1000.0 / m.wall_ms << ','
                       << num_sets * 1000.0 / end_to_end << ',' << checksum
                       << ',' << (reference.empty() ? "NA" : reference) << ','
                       << match << ',' << wait_policy << '\n';
                std::cout << num_sets << " sets, cpu_fraction "
                          << std::setprecision(2) << fractions[fi]
                          << ": wall " << std::setprecision(1) << m.wall_ms
                          << " ms (cpu " << m.cpu_ms << ", gpu " << m.gpu_ms
                          << "), checksum " << match << '\n';
            }
            output.flush();
        }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hybrid RTA benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
