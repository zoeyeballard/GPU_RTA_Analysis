#include "generator.hpp"
#include "rta.hpp"
#include "rta_hybrid.hpp"
#include "test_evidence.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

const std::vector<double> kFractions{0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                                     0.6, 0.7, 0.8, 0.9, 1.0, 0.37};

// Exact I1 comparison against the serial CPU reference, including per-task
// response times and iteration counts.
bool matches_reference(const gpu_rta::Batch& batch,
                       const std::vector<gpu_rta::RtaSetResult>& reference,
                       const gpu_rta::RtaCompactResults& out,
                       std::uint32_t* bad_set) {
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        const gpu_rta::RtaSetResult& ref = reference[s];
        bool ok = out.schedulable[s] == (ref.schedulable ? 1u : 0u) &&
                  out.first_failing[s] == ref.first_failing_task &&
                  out.total_iterations[s] == ref.total_iterations;
        for (std::uint32_t i = 0; ok && i < ref.tasks.size(); ++i) {
            const std::size_t at =
                static_cast<std::size_t>(s) * gpu_rta::MAX_TASKS + i;
            ok = out.response[at] == ref.tasks[i].response_time &&
                 out.iterations[at] == ref.tasks[i].iterations;
        }
        if (!ok) {
            *bad_set = s;
            return false;
        }
    }
    return true;
}

bool identical(const gpu_rta::RtaCompactResults& a,
               const gpu_rta::RtaCompactResults& b) {
    return a.schedulable == b.schedulable &&
           a.first_failing == b.first_failing &&
           a.total_iterations == b.total_iterations &&
           a.response == b.response && a.iterations == b.iterations;
}

int run_i5() {
    gpu_rta::GeneratorConfig config;
    config.seed = 0x0badc0ffee123457ULL;
    config.num_sets = 20000;
    config.num_tasks = 16;
    config.target_utilization = 0.9;
    const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
    const auto reference = gpu_rta::rta_batch(batch);

    struct Shape { std::uint32_t streams, subchunks; };
    const Shape shapes[] = {{1, 1}, {2, 4}, {3, 7}};
    std::uint64_t checks = 0;
    for (double fraction : kFractions) {
        gpu_rta::RtaCompactResults first;
        bool have_first = false;
        for (int threads : {1, 12}) {
            for (const Shape& shape : shapes) {
                gpu_rta::HybridRtaConfig hybrid;
                hybrid.cpu_threads = threads;
                hybrid.streams = shape.streams;
                hybrid.subchunks = shape.subchunks;
                hybrid.full = true;
                gpu_rta::HybridRtaSession session(batch.num_sets, hybrid);
                gpu_rta::RtaCompactResults out;
                session.run(batch, fraction, out);
                std::uint32_t bad = 0;
                if (!matches_reference(batch, reference, out, &bad) ||
                    (have_first && !identical(first, out))) {
                    std::fprintf(stderr,
                                 "Hybrid I5 mismatch fraction=%.2f threads=%d "
                                 "streams=%u subchunks=%u set=%u\n",
                                 fraction, threads, shape.streams,
                                 shape.subchunks, bad);
                    return 1;
                }
                if (!have_first) {
                    first = out;
                    have_first = true;
                }
                checks += batch.num_sets;
            }
        }
    }
    gpu_rta_test::append_evidence(
        "I5", "rta_hybrid_i5", "PASS", batch.num_sets,
        checks / batch.num_sets, "16", "0.90",
        "hybrid CPU fractions 0..1 x OpenMP threads 1/12 x streams/subchunks "
        "1/1;2/4;3/7",
        1, "Identical full outputs across thread counts and GPU chunking");
    std::printf("Hybrid I5 (threads 1/12, 3 stream shapes, %zu fractions): "
                "PASS\n", kFractions.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--i5") == 0) {
        return run_i5();
    }

    gpu_rta::GeneratorConfig config;
    config.seed = 0x5ca1ab1e0ddba11ULL;
    std::uint64_t checks = 0;
    std::uint32_t cells = 0;

    // Tiny batches exercise splits that leave one side with 0 or 1 sets.
    for (std::uint32_t tiny : {1u, 2u, 3u}) {
        config.num_sets = tiny;
        config.num_tasks = 8;
        config.target_utilization = 0.9;
        const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
        const auto reference = gpu_rta::rta_batch(batch);
        gpu_rta::HybridRtaConfig hybrid;
        hybrid.full = true;
        gpu_rta::HybridRtaSession session(batch.num_sets, hybrid);
        for (double fraction : kFractions) {
            gpu_rta::RtaCompactResults out;
            session.run(batch, fraction, out);
            std::uint32_t bad = 0;
            if (!matches_reference(batch, reference, out, &bad)) {
                std::fprintf(stderr, "Hybrid tiny mismatch n=%u f=%.2f\n",
                             tiny, fraction);
                return 1;
            }
        }
    }

    config.num_sets = 50000;
    for (std::uint32_t tasks : {16u, 32u}) {
        for (double utilization : {0.5, 0.8, 1.0}) {
            config.num_tasks = tasks;
            config.target_utilization = utilization;
            const gpu_rta::Batch batch = gpu_rta::generate_batch(config);
            const auto reference = gpu_rta::rta_batch(batch);
            gpu_rta::HybridRtaConfig hybrid;
            hybrid.full = true;
            gpu_rta::HybridRtaSession session(batch.num_sets, hybrid);
            for (double fraction : kFractions) {
                gpu_rta::RtaCompactResults out;
                const auto timing = session.run(batch, fraction, out);
                std::uint32_t bad = 0;
                if (timing.cpu_sets + timing.gpu_sets != batch.num_sets ||
                    !matches_reference(batch, reference, out, &bad)) {
                    std::fprintf(stderr,
                                 "Hybrid I1 mismatch tasks=%u U=%.2f f=%.2f "
                                 "set=%u\n",
                                 tasks, utilization, fraction, bad);
                    return 1;
                }
                checks += batch.num_sets;
            }
            ++cells;
            std::printf("tasks=%u U=%.2f: all %zu fractions match CPU\n",
                        tasks, utilization, kFractions.size());
        }
    }
    gpu_rta_test::append_evidence(
        "I1", "rta_hybrid_test", "PASS", 50000,
        checks / 50000, "16;32", "0.50;0.80;1.00",
        "hybrid CPU fractions 0.0..1.0 step 0.1 plus 0.37; full mode", 1,
        "Schedulability, first failure, iterations and per-task R/iterations "
        "match serial CPU at every split; tiny 1-3 set batches also pass");
    std::printf("Hybrid I1 full-mode parity: PASS (%llu set checks)\n",
                static_cast<unsigned long long>(checks));
    return 0;
}
