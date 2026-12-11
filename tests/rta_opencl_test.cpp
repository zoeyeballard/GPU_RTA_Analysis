#include "generator.hpp"
#include "rta.hpp"
#include "rta_opencl.hpp"
#include "test_evidence.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

bool same(const gpu_rta::RtaSetResult& expected,
          const gpu_rta::RtaSetResult& actual) {
    if (expected.schedulable != actual.schedulable ||
        expected.first_failing_task != actual.first_failing_task ||
        expected.total_iterations != actual.total_iterations ||
        expected.tasks.size() != actual.tasks.size()) {
        return false;
    }
    for (std::size_t task = 0; task < expected.tasks.size(); ++task) {
        if (expected.tasks[task].response_time !=
                actual.tasks[task].response_time ||
            expected.tasks[task].iterations != actual.tasks[task].iterations) {
            return false;
        }
    }
    return true;
}

void compare_batch(gpu_rta::OpenClRtaSession& session,
                   const gpu_rta::Batch& batch) {
    const auto expected = gpu_rta::rta_batch(batch);
    const auto actual = session.run(batch);
    if (expected.size() != actual.sets.size()) {
        throw std::runtime_error("OpenCL RTA returned the wrong set count");
    }
    for (std::size_t set = 0; set < expected.size(); ++set) {
        if (!same(expected[set], actual.sets[set])) {
            throw std::runtime_error("OpenCL RTA mismatch at set " +
                                     std::to_string(set));
        }
    }
}

}  // namespace

int main() {
    gpu_rta::OpenClRtaSession session(1000, true);
    std::uint32_t cells = 0;
    for (std::uint32_t tasks : {4u, 8u, 16u, 32u}) {
        for (double utilization : {0.5, 0.8, 1.0}) {
            gpu_rta::GeneratorConfig config;
            config.seed = UINT64_C(0x123456789abcdef0) ^
                          (static_cast<std::uint64_t>(tasks) << 32) ^
                          static_cast<std::uint64_t>(utilization * 100.0);
            config.num_sets = 1000;
            config.num_tasks = tasks;
            config.target_utilization = utilization;
            compare_batch(session, gpu_rta::generate_batch(config));
            ++cells;
        }
    }

    gpu_rta::Batch edge;
    edge.num_sets = 2;
    edge.n = {0, 2};
    edge.sets.resize(2);
    edge.sets[1].tasks = {
        {2, 5, 5, 0},
        {4, 7, 7, 1},
    };
    compare_batch(session, edge);

    gpu_rta::Batch overflow;
    overflow.num_sets = 1;
    overflow.n = {2};
    overflow.sets.resize(1);
    overflow.sets[0].tasks = {
        {std::numeric_limits<std::uint32_t>::max(), 1,
         std::numeric_limits<std::uint32_t>::max(), 0},
        {1, std::numeric_limits<std::uint32_t>::max(),
         std::numeric_limits<std::uint32_t>::max(), 1},
    };
    bool overflow_reported = false;
    try {
        session.run(overflow);
    } catch (const std::overflow_error&) {
        overflow_reported = true;
    }
    if (!overflow_reported) {
        std::fprintf(stderr, "OpenCL RTA did not report arithmetic overflow\n");
        return 1;
    }

    gpu_rta_test::append_evidence(
        "I1", "rta_opencl_test", "PASS", 1000, cells, "4;8;16;32",
        "0.50;0.80;1.00", "CPU/OpenCL thread-per-set RTA", 1,
        "Exact schedulability, failure index, iteration, and per-task response checks; empty-set and overflow cases");
    std::puts("OpenCL RTA I1 parity: PASS (12,000 generated sets plus edge cases)");
    return 0;
}
